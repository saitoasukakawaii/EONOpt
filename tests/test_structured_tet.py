import sys, unittest
from pathlib import Path
sys.path.insert(0,str(Path(__file__).resolve().parents[1]/"tools"))
from structured_tet import box_mesh
def parse(text):
    lines=text.splitlines();start=lines.index("$Nodes");num=int(lines[start+1])
    nodes={int(l.split()[0]):list(map(float,l.split()[1:])) for l in lines[start+2:start+2+num]}
    start=lines.index("$Elements");ele=[list(map(int,l.split())) for l in lines[start+2:-1]]
    return nodes,ele
class Mesh(unittest.TestCase):
    def test_positive_tets_and_matching_interface(self):
        a,stats=box_mesh(3,4,5,0,1,1,10)
        b,s=box_mesh(2,4,5,1,1.25,11,20,1000000)
        def check(text,tag):
            nodes,ele=parse(text);volume=0;faces=set()
            for e in ele:
                if e[1]==4:
                    x,y,z,w=[nodes[i] for i in e[5:]]
                    u=[j-i for i,j in zip(x,y)];v=[j-i for i,j in zip(x,z)];t=[j-i for i,j in zip(x,w)]
                    det=u[0]*(v[1]*t[2]-v[2]*t[1])-u[1]*(v[0]*t[2]-v[2]*t[0])+u[2]*(v[0]*t[1]-v[1]*t[0])
                    self.assertGreater(det,0);volume+=det/6
                elif e[3]==tag:faces.add(tuple(sorted(tuple(nodes[i]) for i in e[5:])))
            return volume,faces
        va,fa=check(a,2);vb,fb=check(b,11)
        self.assertAlmostEqual(va,1);self.assertAlmostEqual(vb,.25);self.assertEqual(fa,fb)
        self.assertEqual(len(fa),40)
        self.assertEqual(stats["tetrahedra"],360);self.assertEqual(s["tetrahedra"],240)
if __name__=="__main__":unittest.main()
