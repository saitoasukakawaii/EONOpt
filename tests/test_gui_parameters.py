import copy
import hashlib
import json
import math
from pathlib import Path
import subprocess
import sys
import tempfile
import unittest

sys.path.insert(0, str(Path(__file__).resolve().parents[1]/'tools'))
import gui_parameters as gp


def fixture():
    return {'schema': gp.CONFIG, 'parameters': [
        {'name':'R', 'quantity':'resistance', 'unit':'mmHg*s/mL', 'solver_unit':'Pa*s/m^3',
         'lower':.5, 'upper':2., 'initial':1., 'scale':'linear', 'prior_mean':1.2, 'prior_sd':.3},
        {'name':'C', 'quantity':'compliance', 'unit':'mL/mmHg', 'solver_unit':'m^3/Pa',
         'lower':.1, 'upper':3., 'initial':1., 'scale':'linear', 'prior_mean':1., 'prior_sd':.2}],
        'responses': [
            {'name':'pressure', 'quantity':'pressure', 'unit':'mmHg', 'solver_unit':'Pa'},
            {'name':'flow', 'quantity':'flow', 'unit':'L/min', 'solver_unit':'m^3/s'}],
        'observations': [{'name':'train', 'role':'train', 'responses': [
            {'name':'pressure', 'unit':'kPa', 'value':12., 'sigma':.3},
            {'name':'flow', 'unit':'mL/s', 'value':80., 'sigma':2.}]}]}


class TestContract(unittest.TestCase):
    def test_physical_units_and_priors(self):
        x = gp.compile_config(fixture())
        r,c = x['parameters']
        self.assertAlmostEqual(r['solver_values']['initial'], 133322000.)
        self.assertAlmostEqual(r['solver_values']['prior_sd'], 39996600.)
        self.assertAlmostEqual(c['solver_values']['initial'], 1e-6/133.322)
        self.assertEqual(x['legacy_inverse_parameters'][0]['name'], 'R')
        self.assertEqual(x['collection_outputs'], [{'name':'pressure','unit':'Pa'}, {'name':'flow','unit':'m^3/s'}])
        self.assertEqual(x['observations'][0]['observed'][0], 12000.)
        self.assertEqual(x['observations'][0]['sigma'][0], 300.)
        self.assertAlmostEqual(x['observations'][0]['observed'][1], 80e-6)
        self.assertAlmostEqual(x['observations'][0]['sigma'][1], 2e-6)
        self.assertAlmostEqual((13.-12.)/.3, (13000.-12000.)/300.)
        body = dict(x); self.assertEqual(body.pop('contract_sha256'), gp.digest(body))
        self.assertEqual(x['space_sha256'], hashlib.sha256(x['space_text'].encode('ascii')).hexdigest())
        self.assertEqual(x, gp.compile_config(fixture()))

    def test_log_and_legacy_separation(self):
        c = fixture(); c['parameters'][0]['scale'] = 'log'
        x = gp.compile_config(c)
        self.assertIsNone(x['legacy_inverse_parameters'])
        row = x['space_text'].splitlines()[0].split()
        self.assertEqual((row[0], row[-1]), ('R', 'log'))
        self.assertAlmostEqual(math.log(float(row[2]))-math.log(float(row[1])), math.log(4.))
        c['parameters'][0]['lower'] = 0.
        with self.assertRaisesRegex(ValueError, 'log bounds'):
            gp.compile_config(c)

    def test_model_and_response_order(self):
        model = {'parameters':['R','C'], 'responses':['pressure','flow'], 'command':['never-run']}
        x = gp.compile_config(fixture(), [model])
        self.assertEqual(x['model_layout_sha256'], [gp.digest(model)])
        self.assertNotIn('never-run', gp.canonical(x).decode())
        model['parameters'].reverse()
        with self.assertRaisesRegex(ValueError, 'order mismatch'):
            gp.compile_config(fixture(), [model])
        c = fixture(); c['observations'][0]['responses'].reverse()
        with self.assertRaisesRegex(ValueError, 'order mismatch'):
            gp.compile_config(c)

    def test_wrong_dimensions_and_unknown_units(self):
        for unit in ('mL','mmhg','unknown'):
            c = fixture(); c['responses'][0]['solver_unit'] = unit
            with self.assertRaisesRegex(ValueError, 'incompatible unit'):
                gp.compile_config(c)
        c = fixture(); c['observations'][0]['responses'][0]['unit'] = 's'
        with self.assertRaisesRegex(ValueError, 'incompatible unit'):
            gp.compile_config(c)
        c = fixture(); c['observations'][0]['responses'][0]['sigma'] = 0.
        with self.assertRaisesRegex(ValueError, 'nonpositive'):
            gp.compile_config(c)

    def test_numeric_bounds_and_overflow(self):
        for value in (True, float('inf'), float('nan'), 10**400):
            c = fixture(); c['parameters'][0]['initial'] = value
            with self.assertRaises(ValueError):
                gp.compile_config(c)
        c = fixture(); c['parameters'][0]['upper'] = 1e308
        with self.assertRaisesRegex(ValueError, 'overflow'):
            gp.compile_config(c)
        with self.assertRaisesRegex(ValueError, 'underflow'):
            gp.convert(5e-324, 1e-6)
        c = fixture(); c['parameters'][0]['initial'] = 5.
        with self.assertRaisesRegex(ValueError, 'bounds'):
            gp.compile_config(c)
        c = fixture(); c['parameters'][0].pop('prior_sd')
        with self.assertRaisesRegex(ValueError, 'parameter fields'):
            gp.compile_config(c)

    def test_duplicate_and_invalid_fields(self):
        c = fixture(); c['parameters'][1]['name'] = 'R'
        with self.assertRaisesRegex(ValueError, 'duplicate'):
            gp.compile_config(c)
        c = fixture(); c['parameters'][0]['name'] = '# hidden'
        with self.assertRaisesRegex(ValueError, 'invalid name'):
            gp.compile_config(c)
        c = fixture(); c['command'] = ['never-run']
        with self.assertRaisesRegex(ValueError, 'invalid parameter configuration'):
            gp.compile_config(c)

    def test_cli_no_clobber_verify_and_relocation(self):
        with tempfile.TemporaryDirectory(prefix='eonopt config ') as folder:
            root = Path(folder)
            config, output = root/'config.json', root/'contract.json'
            config.write_bytes(gp.canonical(fixture()))
            def run(command, dest=output):
                return subprocess.run([sys.executable, '-E', '-s', gp.__file__, command, '--config', str(config),
                                       '--contract', str(dest)], capture_output=True, text=True, cwd=root)
            p = run('compile'); self.assertEqual(p.returncode, 0, p.stderr)
            old = output.read_bytes()
            self.assertEqual(run('verify').returncode, 0)
            self.assertNotEqual(run('compile').returncode, 0)
            self.assertEqual(output.read_bytes(), old)
            self.assertNotEqual(run('compile', config).returncode, 0)
            forged = json.loads(old); forged['collection_outputs'][0]['unit'] = 'mmHg'
            forged.pop('contract_sha256'); forged['contract_sha256'] = gp.digest(forged)
            output.write_bytes(gp.canonical(forged))
            self.assertNotEqual(run('verify').returncode, 0)
            output.write_bytes(old)
            config.write_text('{"schema":1,"schema":2}', encoding='ascii')
            self.assertNotEqual(run('verify').returncode, 0)
            self.assertEqual(output.read_bytes(), old)


if __name__ == '__main__':
    unittest.main()
