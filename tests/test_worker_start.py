"""A failed launch must leave a retryable task and its saved review intact."""
import json
from pathlib import Path
from types import SimpleNamespace

import pytest

from videowipe.server import service
from videowipe.server.jobs import Job, JobBusy, JobStore
from videowipe.server.schemas import ConfirmRequest, RetryRequest, TrialRequest
from videowipe.server.service import CleanupService


@pytest.mark.parametrize('stage,failure', [
    ('confirm', 'save'), ('confirm', 'start'), ('confirm', 'plan'),
    ('trial', 'save'), ('trial', 'start'),
    ('retry', 'save'), ('retry', 'start'),
    ('retry_full', 'save'), ('retry_full', 'start'),
])
def test_failed_worker_launch_preserves_review(tmp_path, monkeypatch, stage, failure):
    store = JobStore(lambda: tmp_path)
    cleanup = CleanupService(store)
    job = store.create_job()
    job.state = 'error' if stage.startswith('retry') else 'done'
    job.final_plan_ready = stage != 'retry'
    job.failed_stage = 'detect' if stage == 'retry' else 'full'
    job.review_ready = True
    job.overrides = {'selected_ids': ['c1'], 'bbox_overrides': {}}
    job.review_revision = 2
    job.operation_id = 'previous'
    job.result_path = str(tmp_path / job.id / 'successful.mp4')
    job.save()
    before = job.capture_rollback_state()
    previous_token = job.runtime.token
    store.release_job(job.id)
    monkeypatch.setattr(cleanup, 'save_review', lambda *args: (
        SimpleNamespace(source=SimpleNamespace(fps=25)), ['c1']))
    monkeypatch.setattr(service, 'trial_range', lambda *args: (0, 75))
    monkeypatch.setattr(service, 'save_wipe_plan', lambda *args: None)
    original_save = job.save

    def save():
        if failure == 'save' and job.state in {'running', 'trial_running', 'pending'}:
            raise OSError('disk full')
        original_save()

    monkeypatch.setattr(job, 'save', save)

    def fail(*args, **kwargs):
        raise OSError('launch failed')

    monkeypatch.setattr(service.threading.Thread, 'start', fail)
    if failure == 'plan':
        monkeypatch.setattr(service, 'save_wipe_plan', fail)
    endpoint = cleanup.retry if stage.startswith('retry') else getattr(cleanup, stage)
    body = (RetryRequest(operation_id='new') if stage.startswith('retry')
            else (TrialRequest if stage == 'trial' else ConfirmRequest)(operation_id='new'))
    with pytest.raises(OSError):
        endpoint(job, body)
    assert job.capture_rollback_state() == before
    assert job.runtime.token is previous_token
    assert store.get_current_job() is None
    persisted = json.loads((tmp_path / job.id / 'job.json').read_text())
    assert persisted['state'] == before['state']
    assert persisted['overrides'] == before['review'].overrides
    assert persisted['operation_id'] == before['operation_id']


def test_launch_rollback_does_not_release_another_task(tmp_path, monkeypatch):
    store = JobStore(lambda: tmp_path)
    cleanup = CleanupService(store)
    owner = store.create_job()
    other = Job('other', '', str(tmp_path))
    monkeypatch.setattr(other, 'save', lambda: None)
    with pytest.raises(JobBusy), cleanup.worker_start(other):
        store.reserve_job(other)
    assert store.get_current_job() is owner
    with pytest.raises(OSError), cleanup.worker_start(owner):
        raise OSError('launch failed')
    assert store.get_current_job() is owner


def test_failed_worker_launch_restores_in_place_edits_without_replacing_locks(tmp_path, monkeypatch):
    store = JobStore(lambda: tmp_path)
    cleanup = CleanupService(store)
    job = store.create_job()
    job.final_plan_ready = job.review_ready = True
    job.state = 'done'
    job.review.overrides = {'selected_ids': ['c1'], 'bbox_overrides': {'c1': [0, 0, 4, 4]}}
    job.trials.trial = {'request': {'start_seconds': 0}}
    job.result.review_marks = [{'frame_index': 0, 'status': 'seen'}]
    job.runtime.phase_counts = {'plan': [1, 1]}
    job.save()
    before = job.capture_rollback_state()
    lock, media_lock, token = job.runtime.lock, job.runtime.media_lock, job.runtime.token
    readers, playback = job.runtime.readers, job.runtime.playback
    monkeypatch.setattr(cleanup, 'save_review', lambda *args: (None, ['c1']))
    monkeypatch.setattr(service, 'save_wipe_plan', lambda *args: None)

    def fail_start(_thread):
        job.review.overrides['selected_ids'].append('c2')
        job.review.overrides['bbox_overrides']['c1'][0] = 2
        job.trials.trial['request']['start_seconds'] = 1
        job.result.review_marks[0]['status'] = 'issue'
        job.runtime.phase_counts['run'] = [0, 8]
        job.save()
        raise OSError('launch failed')

    monkeypatch.setattr(service.threading.Thread, 'start', fail_start)
    with pytest.raises(OSError, match='launch failed'):
        cleanup.confirm(job, ConfirmRequest(operation_id='new'))

    assert job.capture_rollback_state() == before
    assert job.runtime.lock is lock
    assert job.runtime.media_lock is media_lock
    assert job.runtime.token is token
    assert job.runtime.readers is readers
    assert job.runtime.playback is playback
    assert store.get_current_job() is job
    persisted = json.loads((Path(job.output_dir) / 'job.json').read_text())
    assert persisted['overrides'] == before['review'].overrides
    assert persisted['trial'] == before['trials'].trial
    assert persisted['review_marks'] == before['result'].review_marks
    job.review.overrides['selected_ids'].append('c3')
    assert before['review'].overrides['selected_ids'] == ['c1']
