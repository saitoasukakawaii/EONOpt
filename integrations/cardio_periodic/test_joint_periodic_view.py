import copy
import json
import math
from pathlib import Path
import shutil
import subprocess
import sys
import tempfile
import unittest

import audit_joint_periodic as audit
import joint_periodic_view as view
from test_audit_joint_periodic import encode, fixture


class Tests(unittest.TestCase):
    def setUp(self):
        s, r = fixture()
        self.summary, self.rows = encode(s), encode(r)

    def test_stable_view_and_provenance(self):
        a = view.build(self.summary, self.rows)
        self.assertEqual(a, view.build(self.summary, self.rows))
        self.assertEqual(a['schema'], view.SCHEMA)
        self.assertEqual(a['source']['audit_sha256'], audit.audit(self.summary, self.rows)['audit_sha256'])
        body = dict(a)
        self.assertEqual(body.pop('view_sha256'), audit.digest(audit.canonical(body)))
        self.assertEqual([x['name'] for x in a['parameters']], list(audit.NAMES))
        self.assertEqual([x['unit'] for x in a['parameters']], ['mmHg*s/mL', 'mmHg', 'mmHg'])
        self.assertEqual([x['fixture_truth'] for x in a['parameters']], list(audit.TRUTH))
        self.assertEqual(a['diagnostics']['data_rank'], 3)
        self.assertEqual([x['role'] for x in a['objectives']], ['training', 'holdout'])
        self.assertEqual(a['qualification'], 'independent_numerical_fixture_audit_only')

    def test_residual_mapping_and_prospective_separation(self):
        a = view.build(self.summary, self.rows)
        self.assertEqual([x['name'] for x in a['observations']], ['training_a','training_b','holdout'])
        data = audit.csv_rows(self.rows)
        train = [x for x in data[1:] if x[0] == 'train_final']
        second = a['observations'][1]['observations']
        self.assertEqual(second[3]['channel'], 'inlet_interval_transport')
        self.assertEqual((second[3]['start_s'],second[3]['end_s']),(.2,.35))
        self.assertEqual(second[3]['final_weighted_unit_jacobian'], list(map(float,train[9][3:])))
        prospective = a['prospective']
        self.assertFalse(prospective['acquired'])
        self.assertEqual([x['name'] for x in prospective['selected']],['prospective_b','prospective_c'])
        self.assertEqual([x['selected_order'] for x in prospective['candidates']],[None,1,2])
        for item in prospective['candidates']:
            self.assertFalse(item['acquired'])
            self.assertNotIn('residual', item)
            self.assertEqual(len(item['weighted_unit_jacobian']),6)
        self.assertFalse(a['local_uncertainty']['planned_is_observed'])

    def test_correlations_and_sd(self):
        a = view.build(self.summary, self.rows)
        unc = a['local_uncertainty']
        for prefix in ('baseline','planned'):
            cov, corr = unc[prefix+'_covariance'],unc[prefix+'_correlation']
            for i in range(3):
                self.assertAlmostEqual(corr[i][i],1.)
                self.assertAlmostEqual(math.sqrt(cov[i][i]),a['parameters'][i][prefix+'_local_sd'])
                for j in range(3):
                    self.assertAlmostEqual(corr[i][j],cov[i][j]/math.sqrt(cov[i][i]*cov[j][j]))
        for x in a['parameters']:
            self.assertGreater(x['planned_relative_sd_reduction'],0.)

    def test_invalid_source_rejected(self):
        s,r = fixture()
        r[1][-1]+=1.
        with self.assertRaisesRegex(ValueError,'Jacobian'):
            view.build(encode(s),encode(r))
        with self.assertRaisesRegex(ValueError,'byte limit'):
            view.build(b'x'*(audit.MAX_BYTES+1), self.rows)

    def test_relocated_cli_verify_and_forged_digest(self):
        with tempfile.TemporaryDirectory() as folder:
            root=Path(folder);tools=root/'relocated tools';tools.mkdir()
            for module in (view,audit):
                shutil.copyfile(module.__file__,tools/Path(module.__file__).name)
            s,r,o=root/'summary.csv',root/'rows.csv',root/'view.json'
            s.write_bytes(self.summary);r.write_bytes(self.rows)
            def run(command, destination=o):
                return subprocess.run([sys.executable,'-E','-s',str(tools/'joint_periodic_view.py'),command,
                                       '--summary',str(s),'--rows',str(r),'--view',str(destination)],
                                      cwd=root,capture_output=True,text=True)
            result=run('build');self.assertEqual(result.returncode,0,result.stderr)
            original=o.read_bytes();self.assertEqual(run('verify').returncode,0)
            forged=json.loads(original);forged.pop('view_sha256');forged['parameters'][0]['recovered']=3.
            forged['view_sha256']=audit.digest(audit.canonical(forged))
            o.write_bytes(audit.canonical(forged));self.assertNotEqual(run('verify').returncode,0)
            self.assertEqual(run('build').returncode,0);self.assertEqual(o.read_bytes(),original)
            self.assertNotEqual(run('build',s).returncode,0);self.assertEqual(s.read_bytes(),self.summary)
            o.write_text('{"schema":1,"schema":2}',encoding='ascii');self.assertNotEqual(run('verify').returncode,0)
            o.write_bytes(original);r.write_bytes(self.rows[:-20]);self.assertNotEqual(run('build').returncode,0)
            self.assertEqual(o.read_bytes(),original)


if __name__ == '__main__':
    unittest.main()
