"""Deterministic conforming structured Tet4 boxes in Gmsh 2.2 ASCII.
Boundary triangles are derived from the tetrahedra, not independently meshed.
The shared y/z lattice gives a matching x-plane interface.
"""
from itertools import permutations, combinations
from collections import Counter

def box_mesh(nx,ny,nz,xmin,xmax,tag0,region,offset=0):
    if any(type(n) is not int or n<1 or n>100 for n in (nx,ny,nz)) or not xmin<xmax:
        raise ValueError("invalid structured mesh")
    shape=(nx,ny,nz);nodes={};index={}
    for k in range(nz+1):
        for j in range(ny+1):
            for i in range(nx+1):
                n=offset+1+len(nodes);index[(i,j,k)]=n;nodes[n]=(i,j,k)
    tets=[];faces=Counter()
    for k in range(nz):
        for j in range(ny):
            for i in range(nx):
                for perm in permutations(range(3)):
                    c=[i,j,k];v=[index[tuple(c)]]
                    for axis in perm:c[axis]+=1;v.append(index[tuple(c)])
                    parity=sum(perm[a]>perm[b] for a in range(3) for b in range(a+1,3))
                    if parity%2:v[1],v[2]=v[2],v[1]
                    tets.append(v)
                    faces.update(tuple(sorted(face)) for face in combinations(v,3))
    boundary=[]
    for face,count in sorted(faces.items()):
        if count==2:continue
        if count!=1:raise RuntimeError("nonmanifold Tet4 fixture")
        tags=[]
        for axis,n in enumerate(shape):
            for side,edge in enumerate((0,n)):
                if all(nodes[v][axis]==edge for v in face):tags.append(tag0+2*axis+side)
        if len(tags)!=1:raise RuntimeError("unexpected interior boundary")
        boundary.append((tags[0],face))
    if len(tets)!=6*nx*ny*nz or len(boundary)!=4*(nx*ny+ny*nz+nz*nx):
        raise RuntimeError("mesh topology count mismatch")
    names=("x_min","x_max","y_min","y_max","z_min","z_max")
    out=["$MeshFormat","2.2 0 8","$EndMeshFormat","$PhysicalNames","7"]
    out.extend(f'2 {tag0+i} "{name}"' for i,name in enumerate(names))
    out.extend([f'3 {region} "domain"','$EndPhysicalNames','$Nodes',str(len(nodes))])
    for node,(i,j,k) in nodes.items():out.append(f"{node} {xmin+(xmax-xmin)*i/nx:.17g} {j/ny:.17g} {k/nz:.17g}")
    out.extend(["$EndNodes","$Elements",str(len(boundary)+len(tets))])
    for e,(tag,face) in enumerate(boundary,1):out.append(f"{e} 2 2 {tag} {tag} "+" ".join(map(str,face)))
    for e,tet in enumerate(tets,len(boundary)+1):out.append(f"{e} 4 2 {region} {region} "+" ".join(map(str,tet)))
    out.append("$EndElements")
    return "\n".join(out)+"\n",{"nodes":len(nodes),"tetrahedra":len(tets),"boundary_triangles":len(boundary)}
