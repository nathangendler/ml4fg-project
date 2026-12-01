"""One bounded recovery; preserves the cancelled attempt and all frozen drivers."""
import importlib.util
import json
import math
import os
from pathlib import Path
import shutil
import subprocess
import sys
from datetime import datetime, timezone

ROOT = Path('/home/davidx/Downloads/ml4fg-project')
os.chdir(ROOT)
s = importlib.util.spec_from_file_location('recovery_finalizer', ROOT / 'scripts/replication_finalize.py')
Z = importlib.util.module_from_spec(s)
s.loader.exec_module(Z)
Q, F, B, R, M = Z.Q, Z.F, Z.B, Z.R, Z.Q.M
OLD = 'replication-f3-adaln_reg-s0-c03'
NEW = OLD + '-recovery1'
KEY = 'fold3/adaln_reg/seed0'
AREA = ROOT / 'results/phase7/pbmc-replication/recoveries/cancellation-2026-11-30T1600Z'
STAGE = ROOT / 'data/recovery_reports/cancellation-2026-11-30'
LEDGER = ROOT / 'results/phase7/modal_usage.json'
PLAN = ROOT / 'results/phase7/pbmc-replication/job_plan.json'
QP = ROOT / 'data/recovery_reports/replication-f40cac3b5960ea99460b.queue.json'
FP = PLAN.parent / 'finalization.json'
MODAL = str(ROOT / 'scripts/modal_detached.sh')
os.environ['ML4FG_MODAL_CLI'] = '/home/davidx/.local/bin/modal'

def rel(p):
    return str(Path(p).relative_to(ROOT))

def main():
    plan, q, fj, ledger = map(F.read_json, [PLAN, QP, FP, LEDGER])
    assert q['status'] == 'failed' and q['next_index'] == len(q['events']) == 13 and q['active_job_id'] == OLD
    assert fj['status'] == 'failed' and not fj['inference_jobs']
    Z.check_drivers(fj)
    protocol, manifest, entries = Q.validate_plan(plan, q['manifest_sha256'])
    previous_inputs, old_report = Q.prior_state(protocol, entries[KEY])
    old_path = PLAN.parent / 'jobs' / (OLD + '.json')
    old_job = F.read_json(old_path)
    old_record_path = ROOT / 'data/recovery_reports' / (OLD + '.dispatch.json')
    old_record = F.read_json(old_record_path)
    assert old_record['status'] == 'cli_failed' and old_record['returncode'] == 1
    assert old_record['job_sha256'] == F.sha256(old_path)
    M.validate_dispatch(old_job, ledger)
    assert old_job['runs'][0]['resources']['max_hours'] == 2.55
    app_proof = F.read_json(STAGE / 'stopped-app-proof.json')
    assert app_proof['app_id'] == 'ap-Od3OLxSmj2PCyYuadNJnYl' and app_proof['state'] == 'stopped'
    assert not app_proof['active_project_apps'] and app_proof['remote_outcome_absent']
    age = (datetime.now(timezone.utc) - datetime.fromisoformat(app_proof['checked_at_utc'])).total_seconds()
    assert 0 <= age < 900
    directory = Path(old_report['checkpoint_path']).parent
    cp = STAGE / 'ckpt-000011.pt'
    sidecar = STAGE / 'identity.json'
    identity = F.read_json(sidecar)
    assert identity == old_report['identity']
    cp_hash, sidecar_hash = F.sha256(cp), F.sha256(sidecar)
    M.verify_checkpoint(cp, cp_hash, sidecar, sidecar_hash)
    before = F.torch.load(ROOT / old_report['checkpoint_path'], weights_only=False, map_location='cpu')
    restored = F.torch.load(cp, weights_only=False, map_location='cpu')
    assert restored['run_identity_sha256'] == before['run_identity_sha256'] and restored['config'] == before['config']
    assert restored['history'][:len(before['history'])] == before['history']
    assert restored['step'] > before['step'] and before['hours'] < restored['hours'] < 2.55
    timeout = math.ceil((2.55 - restored['hours']) * 3600) + 540
    assert timeout <= 3600
    prices = F.read_json(ROOT / 'results/interpretability/pricing-2026-11-30.json')
    assert prices['verified_date'] == datetime.now(timezone.utc).date().isoformat()
    assert prices['t4_rate'] == B.GPU_RATES['T4'] and prices['cpu_rate'] == B.CPU_RATE and prices['memory_rate'] == B.RAM_RATE
    updated = B.finish(ledger, OLD, status='cancelled', app_id=app_proof['app_id'])
    updated['replication_budget']['price_verified_date'] = prices['verified_date']
    updated, _ = B.reserve(updated, NEW, purpose='training', run_key=KEY, gpu='T4', timeout_seconds=timeout)
    updated, reservation = B.dispatch(updated, NEW)
    inputs = {k: v for k, v in old_job['inputs'].items() if Path(k).parent != directory}
    old_cp = old_report['checkpoint_path']
    inputs.update({old_cp: old_report['checkpoint_sha256'], str(directory / cp.name): cp_hash, str(directory / 'identity.json'): sidecar_hash})
    job = dict(old_job, job_id=NEW, timeout_seconds=timeout, inputs=inputs, reservation=reservation)
    M.validate_dispatch(job, updated)
    assert not AREA.exists()
    AREA.mkdir(parents=True)
    archive = AREA / 'provenance'
    files = [PLAN, QP, FP, LEDGER, ROOT / plan['manifest_path'], old_path, old_record_path,
             ROOT / old_record['log_path'], Path(__file__), ROOT / 'scripts/modal_detached.sh',
             STAGE / 'stopped-app-proof.json', ROOT / 'results/interpretability/pricing-2026-11-30.json']
    hashes = {}
    for source in files:
        target = archive / rel(source)
        target.parent.mkdir(parents=True, exist_ok=True)
        shutil.copyfile(source, target)
        assert F.sha256(source) == F.sha256(target)
        hashes[rel(source)] = F.sha256(source)
    evidence = {'schema_version': 1, 'created_at_utc': datetime.now(timezone.utc).isoformat(),
                'cancelled_job_id': OLD, 'recovery_job_id': NEW, 'original_artifacts_sha256': hashes,
                'cause': 'Host suspended 15:58:47–16:18:28 UTC; remote call cancelled 16:00:14 UTC after client loss.',
                'original_reservation_retained_in_full_usd': old_job['reservation']['reserved_usd'],
                'restored_checkpoint': str(directory / cp.name), 'restored_checkpoint_sha256': cp_hash,
                'identity_sha256': sidecar_hash, 'old_step': before['step'], 'restored_step': restored['step'],
                'old_hours': before['hours'], 'restored_hours': restored['hours'], 'cumulative_cap_hours': 2.55,
                'recovery_timeout_seconds': timeout, 'recovery_reserved_usd': reservation['reserved_usd'],
                'restoration_evidence': 'Independently retrieved durable Volume checkpoint; no invented original outcome or commit acknowledgement. Identity/config/history prefix, optimizer/scaler/RNG payload and increasing step/hours verified.',
                'lost_work': 'Work after the durable checkpoint is not restored progress; the cancelled attempt remains fully cost-accounted.',
                'accounting_after_reservation': B.accounting(updated), 'wrapper_sha256': F.sha256(ROOT / 'scripts/modal_detached.sh'),
                'dispatch_behavior': 'Detached app, bounded function timeout, no retries; local collection still required before queue advances.'}
    F.write_once(AREA / 'recovery-plan.json', evidence)
    M.copy_verified(cp, ROOT / directory / cp.name, cp_hash)
    job_path = PLAN.parent / 'jobs' / (NEW + '.json')
    F.write_once(job_path, job)
    R.atomic_json(LEDGER, updated)
    R.atomic_json(AREA / 'status.json', {'status': 'staging', 'job_path': rel(job_path)})
    try:
        for name in [old_cp, str(directory / cp.name), str(directory / 'identity.json'), rel(job_path)]:
            subprocess.run([MODAL, 'volume', 'put', M.VOLUME_NAME, str(ROOT / name), '/' + name, '--force'], check=True, timeout=300)
        R.atomic_json(AREA / 'status.json', {'status': 'recovering', 'job_path': rel(job_path)})
        subprocess.run([sys.executable, '-I', 'scripts/replication_dispatch.py', '--job', rel(job_path), '--modal', MODAL], check=True, timeout=timeout + 120 + 3600)
        ledger = F.read_json(LEDGER)
        record_path = ROOT / 'data/recovery_reports' / (NEW + '.dispatch.json')
        record = F.read_json(record_path)
        assert record['status'] == 'complete' and record['job_sha256'] == F.sha256(job_path)
        saved_dispatch = AREA / 'recovery-dispatch.json'
        shutil.copyfile(record_path, saved_dispatch)
        assert F.sha256(saved_dispatch) == F.sha256(record_path)
        manifest = F.read_json(ROOT / plan['manifest_path'])
        entries = {F.run_key(e): e for e in manifest['runs']}
        _, report = Q.prior_state(protocol, entries[KEY])
        assert report['training_loop_hours'] >= 2.55 or report['stopped_by'] in {'patience', 'backstop'}
        Z.check_drivers(fj)
        assert M.source_hash(ROOT) == plan['source_sha256']
        completion = {'schema_version': 1, 'cancelled_job_id': OLD, 'recovery_job_id': NEW,
                      'recovery_plan_sha256': F.sha256(AREA / 'recovery-plan.json'),
                      'job_path': rel(job_path), 'job_sha256': F.sha256(job_path),
                      'dispatch_record_path': rel(record_path), 'dispatch_record_sha256': F.sha256(record_path),
                      'outcome_path': record['outcome_path'], 'outcome_sha256': record['outcome_sha256'],
                      'report_path': entries[KEY]['report_path'], 'report_sha256': entries[KEY]['report_sha256'],
                      'training_loop_hours': report['training_loop_hours'], 'stopped_by': report['stopped_by'],
                      'checkpoint_sha256': report['checkpoint_sha256'], 'accounting': B.accounting(ledger)}
        F.write_once(AREA / 'completion.json', completion)
        event = {'job_id': OLD, 'status': 'cancelled', 'reason': 'Remote client-loss cancellation; separately reserved recovery resumed durable state to the unchanged cumulative cap.',
                 'recovery_path': rel(AREA / 'completion.json'), 'recovery_sha256': F.sha256(AREA / 'completion.json'),
                 'report_path': entries[KEY]['report_path'], 'report_sha256': entries[KEY]['report_sha256'],
                 'queue_wall_seconds': q['failed_wall_seconds']}
        q['events'].append(event)
        q.update(next_index=14, status='ready', active_job_id=None, manifest_sha256=F.sha256(ROOT / plan['manifest_path']))
        for k in ('error', 'error_type', 'failed_wall_seconds'):
            q.pop(k, None)
        Q.verify_reservations(plan, ledger, q)
        Q.validate_plan(plan, q['manifest_sha256'])
        R.atomic_json(QP, q)
        assert F.sha256(FP) == hashes[rel(FP)]
        FP.unlink()  # Original bytes are verified in tracked provenance; fresh exclusive journal follows.
        launches = []
        for driver, args in [('replication_queue', []), ('replication_finalize', ['--wait-for-queue'])]:
            log_path = ROOT / 'data/recovery_reports' / (driver + '-after-cancellation.log')
            command = ['systemd-inhibit', '--what=idle:sleep', '--mode=block', '--why=Complete bounded PBMC project runs',
                       sys.executable, '-I', 'scripts/' + driver + '.py', '--plan', rel(PLAN), '--modal', MODAL] + args
            with log_path.open('x') as log:
                process = subprocess.Popen(command, cwd=ROOT, stdout=log, stderr=subprocess.STDOUT, start_new_session=True)
            launches.append({'driver': driver, 'pid': process.pid, 'command': command, 'log': rel(log_path)})
        R.atomic_json(AREA / 'status.json', {'status': 'complete_queue_resumed', 'launches': launches,
                      'completed_at_utc': datetime.now(timezone.utc).isoformat()})
    except BaseException as error:
        R.atomic_json(AREA / 'status.json', {'status': 'failed_requires_reconciliation', 'error_type': type(error).__name__, 'error': str(error)})
        raise

if __name__ == '__main__':
    main()
