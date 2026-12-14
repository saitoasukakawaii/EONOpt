import csv
from pathlib import Path
import tempfile
import sys
import unittest

sys.path.insert(0, str(Path(__file__).resolve().parents[1]/'tools'))
from archive_native_conservation import audit


class ArchiveConservation(unittest.TestCase):
    def setUp(self):
        temp = tempfile.TemporaryDirectory()
        self.addCleanup(temp.cleanup)
        self.root = Path(temp.name)
        self.exchange = [['0','0.012','a','p','j','1e-8'],
                         ['0','0.012','b','p','j','-1e-8']]
        self.ledger = [['0','0.012','a','1e-8','1e-8','0','0'],
                       ['0','0.012','b','-1e-8','-1e-8','0','0']]
        self.write_exchange()
        self.write_ledger()
        self.write('interfaces.csv',['time_s','junction','residual_m3'],[['0.012','j','0']])
        self.write('fields.csv',['x_m','area_m2','flow_m3_s','pressure_pa'],[['.001','1e-5','1e-6','10000']])
        (self.root/'complete.json').write_text('{"status":"completed"}',encoding='utf-8')

    def write(self,name,header,rows):
        with (self.root/name).open('w',newline='',encoding='utf-8') as stream:
            writer=csv.writer(stream);writer.writerow(header);writer.writerows(rows)

    def write_exchange(self):
        self.write('exchanges.csv',['t0_s','t1_s','domain','port','junction','inward_volume_m3'],self.exchange)

    def write_ledger(self):
        self.write('ledger.csv',['t0_s','t1_s','domain','delta_storage_m3','port_inward_m3','other_inward_m3','residual_m3'],self.ledger)

    def test_conservation(self):
        result=audit(self.root,.012)
        self.assertEqual(result['max_inventory_m3'],0.)
        self.assertEqual(result['max_junction_m3'],0.)
        self.assertEqual(result['global_budget_m3'],0.)
        self.assertEqual(result['max_flow_m3_s'],1e-6)

    def test_sign(self):
        self.exchange[1][-1]='1e-8';self.write_exchange()
        with self.assertRaisesRegex(ValueError,'inventory conservation'):
            audit(self.root,.012)

    def test_incomplete_ledger(self):
        self.ledger.pop();self.write_ledger()
        with self.assertRaisesRegex(ValueError,'incomplete native domain'):
            audit(self.root,.012)

    def test_duplicate_exchange(self):
        self.exchange.append(self.exchange[0]);self.write_exchange()
        with self.assertRaisesRegex(ValueError,'duplicate native exchange'):
            audit(self.root,.012)

    def test_wrong_horizon(self):
        with self.assertRaisesRegex(ValueError,'incomplete native time horizon'):
            audit(self.root,.024)

    def test_junction_error(self):
        self.write('interfaces.csv',['time_s','junction','residual_m3'],[['0.012','j','1e-8']])
        with self.assertRaisesRegex(ValueError,'junction conservation'):
            audit(self.root,.012)


if __name__=='__main__':
    unittest.main()
