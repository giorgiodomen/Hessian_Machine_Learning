from Repres_utils import CT_ANGLE,CT_BOND,CT_DIHEDRAL,CT_OUTOFPLANE,CT_PLANAR_ANGLE
from numpy import where,array,array_split
from geometric.internal import Distance,Angle,Dihedral,OutOfPlane
from multiprocessing import Pool
from functools import partial


def loop_internals(Internal_ss):
    idxs,non_implemented,coord_types=[],[],[]
    for p in Internal_ss:
        if type(p) is Distance:
            idxs.append((p.a,p.b))
            coord_types.append(CT_BOND)
        elif type(p) is Angle:
            idxs.append((p.a,p.b,p.c))            
            coord_types.append(CT_ANGLE)
        elif type(p) is Dihedral:
            idxs.append((p.a,p.b,p.c,p.d))            
            coord_types.append(CT_DIHEDRAL)
        elif  type(p) is OutOfPlane:
            idxs.append((p.a,p.b,p.c,p.d))        
            coord_types.append(CT_OUTOFPLANE)
        else:
            non_implemented.append(p)
            continue
    return idxs,non_implemented,coord_types

def categorize_coordinates_par(PICs,num_processes = 1):
    chunks= array_split( PICs.Internals,num_processes)
    pool = Pool(processes=num_processes)
    results = pool.map(loop_internals,chunks)
    idxs=[i for r in results for i in r[0] ]
    non_implemented=[i for r in results for i in r[1] ]
    coord_types=[i for r in results for i in r[2] ]
    
    Ncoords=len(idxs)
    print(Ncoords, '  Pics parsed')
    if len(non_implemented)!= 0:   # other coordinates not yet implemented 
        print(non_implemented)
    oop_idxs=[idxs[i] for i in where(array(coord_types)==CT_OUTOFPLANE)[0]]
    for op in oop_idxs:
        ao = where([(i[1]==op[0] and len(i)==3)  for i in idxs])[0]
        for a in ao:
            coord_types[a]=CT_PLANAR_ANGLE
    coord_types=array(coord_types)
    return idxs,coord_types,Ncoords


def categorize_coordinates(PICs,xyz=None):
    idxs,non_implemented,coord_types=[],[],[]
    for p in PICs.Internals:
        if type(p) is Distance:
            idxs.append((p.a,p.b))
            coord_types.append(CT_BOND)
        elif type(p) is Angle:
            idxs.append((p.a,p.b,p.c))            
            coord_types.append(CT_ANGLE)
        elif type(p) is Dihedral:
            idxs.append((p.a,p.b,p.c,p.d))            
            coord_types.append(CT_DIHEDRAL)
        elif  type(p) is OutOfPlane:
            idxs.append((p.a,p.b,p.c,p.d))        
            coord_types.append(CT_OUTOFPLANE)
        else:
            non_implemented.append(p)
            continue
    Ncoords=len(idxs)
    print(Ncoords, '  Pics parsed')
    if len(non_implemented)!= 0:   # other coordinates not yet implemented 
        print(non_implemented)
    oop_idxs=[idxs[i] for i in where(array(coord_types)==CT_OUTOFPLANE)[0]]
    for op in oop_idxs:
        ao = where([(i[1]==op[0] and len(i)==3)  for i in idxs])[0]
        for a in ao:
            coord_types[a]=CT_PLANAR_ANGLE
    coord_types=array(coord_types)
    if xyz is not None:
        q=[]
        for p in PICs.Internals:
            q.append(p.value(xyz) )
        return idxs,q,coord_types,Ncoords
    else:
        return idxs,coord_types,Ncoords