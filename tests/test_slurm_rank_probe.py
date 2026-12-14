import json
from pathlib import Path
import sys
import tempfile
import unittest
from unittest.mock import patch
sys.path.insert(0,str(Path(__file__).resolve().parents[1]/"tools"))
from slurm_rank_probe import record,verify


class RankPlacementTest(unittest.TestCase):
    def test_two_nodes_and_invalid_receipts(self):
        # Synthetic metadata only; actual placement is a separate srun CI job.
        with tempfile.TemporaryDirectory() as d:
            root=Path(d)
            for rank in range(4):
                env={"SLURM_JOB_ID":"42","SLURM_STEP_ID":"0",
                     "SLURM_PROCID":str(rank),"SLURM_LOCALID":str(rank%2),
                     "SLURM_NODEID":str(rank//2),"SLURM_NTASKS":"4",
                     "SLURM_CPUS_PER_TASK":"2"}
                with patch("slurm_rank_probe.socket.gethostname",return_value="host-"+str(rank//2)):
                    record(root,env)
                    with self.assertRaises(FileExistsError):
                        record(root,env)
            self.assertEqual(verify(root,2,2,2)["ranks"],4)
            with self.assertRaises(ValueError):
                verify(root,1,4,2)
            path=root/"rank-3.json"
            original=json.loads(path.read_text())
            for field,value in (("hostname","host-0"),("local_rank",0),("job_id",43),("step_id",1),("cpus_per_task",1)):
                path.write_text(json.dumps({**original,field:value}))
                with self.assertRaises(ValueError):
                    verify(root,2,2,2)
            path.unlink()
            with self.assertRaises(ValueError):
                verify(root,2,2,2)


if __name__=="__main__":
    unittest.main()
