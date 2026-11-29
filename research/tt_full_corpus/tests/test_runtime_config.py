import os
import subprocess
import sys


def test_checkout_uses_private_runtime_settings(tmp_path):
    manifest = tmp_path / "pinned.json"
    manifest.write_text('{"test-recording": [100, "test-hash"]}')
    env = {
        **os.environ,
        "TT_DISTILL_SOL_MODEL": "private-sol-fixture",
        "TT_DISTILL_ASTRA_MODEL": "private-astra-fixture",
        "TT_DISTILL_PINNED_MANIFEST": str(manifest),
        "TT_DISTILL_SPARK_HOST": "private-spark-fixture",
    }
    result = subprocess.run(
        [sys.executable, "-c", """
from research.tt_highlights_v1 import common, judge
from research.tt_cluster_distill import reporting, spark_quality
from research.tt_full_corpus import reviews
assert common.PINNED == {'test-recording': (100, 'test-hash')}
assert common.SOL == reporting.SOL == 'private-sol-fixture'
assert common.ASTRA == reporting.ASTRA == 'private-astra-fixture'
assert set(reviews.STAGES) == set(judge.RATES) == {'private-sol-fixture', 'private-astra-fixture'}
assert spark_quality.SPARK_HOST == 'private-spark-fixture'
"""],
        env=env,
        capture_output=True,
        text=True,
        check=False,
    )
    assert result.returncode == 0, result.stderr
