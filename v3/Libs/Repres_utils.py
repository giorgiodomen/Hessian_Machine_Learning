from numpy import dot,zeros,array,isnan,arccos,sign,max as npmax,all,eye,vstack,einsum,float16
from numpy.linalg import norm,det
from copy import deepcopy

CT_BOND=0
CT_ANGLE=1
CT_DIHEDRAL=2
CT_OUTOFPLANE=3
CT_PLANAR_ANGLE=4
CT_LINEAR_ANGLE=5
CT_TRANSLATION=6

DEBUG=False

CT_STRING={CT_BOND:"BOND",CT_ANGLE:"ANGLE",CT_DIHEDRAL:"DIHEDRAL",
           CT_OUTOFPLANE:"OUTOFPLANE",CT_PLANAR_ANGLE:"PLANAR_ANGLE",\
           CT_PLANAR_ANGLE:"PLANAR_ANGLE",CT_TRANSLATION:"TRANSLATION"}


def sort_trail_list(a_list,fix_len=4):
    """Sort and adds trailing zeros to an input list"""
    while len(a_list)<fix_len:
        a_list.append(0)
    a_list.sort(reverse=True)
    return a_list
def sort_trail_list_of_lists(a_list,fix_len=4):
    """Sort and adds trailing zeros to an input list"""
    a_list.sort(reverse=True)
    a_list=[i for sl in a_list for i in sl] #flatten
    while len(a_list)>fix_len: #shorten if too long
        a_list.pop()
    while len(a_list)<fix_len: #trail 0 if too short
        a_list.append(0)
    return a_list

def sort_idx_diagonal(idx,coord_type,charges,molg):
    if coord_type==CT_BOND:
        i,j=idx
        if DEBUG: print((i,j),molg)
        criteria=[[charges[i],len(molg[i]),*sort_trail_list([charges[x] for x in molg[i]]),i],\
        [charges[j],len(molg[j]),*sort_trail_list([charges[x] for x in molg[j]]),j]]
        criteria.sort(reverse=True)
        return criteria[0][-1],criteria[1][-1]
    elif coord_type==CT_ANGLE or coord_type==CT_PLANAR_ANGLE:
        i,j,k=idx
        criteria=[[charges[i],len(molg[i]),*sort_trail_list([charges[x] for x in molg[i]]),i],\
        [charges[k],len(molg[k]),*sort_trail_list([charges[x] for x in molg[k]]),k]] 
        criteria.sort(reverse=True)
        return criteria[0][-1],j,criteria[1][-1]
    if coord_type==CT_DIHEDRAL:
        i,j,k,l=idx
        criteria=[[charges[i],charges[j],len(molg[j]),len(molg[i]),\
            *sort_trail_list([charges[x] for x in molg[i]]),i,j],\
            [charges[l],charges[k],len(molg[k]),len(molg[l]),\
            *sort_trail_list([charges[x] for x in molg[l]]),l,k]] 
        criteria.sort(reverse=True)
        return criteria[0][-2],criteria[0][-1],criteria[1][-1],criteria[1][-2]
    
def sort_idx_Nondiagonal(idx,key,charges,molg):
    if key=="AAV":
        i,j,k,l=idx
        ang_ij,ang_kl=[[charges[i],i],[charges[j],j]],[[charges[k],k],[charges[l],l]]
        ang_ij.sort(reverse=True)
        ang_kl.sort(reverse=True)
        ang12_s=[ang_ij,ang_kl]
        ang12_s.sort(reverse=True,key= lambda x:(x[0][0],x[1][0]))
        a1,a2=ang12_s[0][0][1],ang12_s[0][1][1]
        a3,a4=ang12_s[1][0][1],ang12_s[1][1][1]
        return a1,a2,a3,a4
       
def dict_of_lists_merge(x, y):
    z = {}
    overlapping_keys = x.keys() & y.keys()
    for key in overlapping_keys:
        z[key] = x[key]+ y[key]
    for key in x.keys() - overlapping_keys:
        z[key] = deepcopy(x[key])
    for key in y.keys() - overlapping_keys:
        z[key] = deepcopy(y[key])
    return z
def atcharges2str(idx):
    rs=''
    for i in idx:
        rs+=str(i)+'_'
    return rs[:-1]

def ICLabel2ModelPath(ic_label):
        coord_type=ic_label[0]
        idxs=ic_label[1:]
        return CT_STRING[coord_type]+'/'+('{}_'*len(idxs)).format(*idxs)[:-1]+'.joblib'

def ICLabel2ModelPath_ND(ic):
        return f"{ic[0]}/{atcharges2str(ic[1])}.joblib"

def build_charg_IC(charges,idxs,coord_types):
    Charg_idx=[]
    for i,idx in enumerate(idxs):
        idch=[charges[c] for c in idx]
        idchR=[charges[c] for c in idx]
        idchR.reverse()
        if coord_types[i]==3 :  # no reorerdering for outofplane
            Charg_idx.append(idch+[0]*(4-len(idx)))
        else:
            Charg_idx.append(max(idch,idchR)+[0]*(4-len(idx)))
    Charg_idx2=zeros((len(Charg_idx),len(Charg_idx),8))
    for i,ci in  enumerate(Charg_idx):
        for j,cj in  enumerate(Charg_idx):
            if coord_types[i]<coord_types[j]:
                Charg_idx2[i,j]=ci+cj
            if coord_types[i]==coord_types[j]:
                Charg_idx2[i,j]=max(ci,cj)+min(ci,cj)
            if coord_types[i]>coord_types[j]:
                Charg_idx2[i,j]=cj+ci
    return(Charg_idx2.T)

def ordered_charges(ci,cj):
    while len(ci)>len(cj):
        cj.append(0)
    while len(cj)>len(ci):
        ci.append(0)
    ci.sort(reverse=True),cj.sort(reverse=True)
    for n,i in enumerate(ci):
        if i>cj[n]:
            return True
        elif cj[n]>i:
            return False
    return True

def dihedral_cos(coords,idx):
    """  cos (alpha)+1
    """
    i,j,k,l=idx
    v1 = (coords[i] - coords[j]) 
    v2 = (coords[l] - coords[k]) 
    w = (coords[k] - coords[j])
    ew = w / norm(w)
    a1 = v1 - dot(v1, ew) * ew
    a2 = v2 - dot(v2, ew) * ew
    if det(array([v2, v1, w]))<1e-3:
        if v1.dot(v2)>0: return 2   # Check code 
        else: return 0
    dot_product = dot(a1, a2) / (norm(a1) * norm(a2))  #cos (dih)
    if dot_product < -1:
        dot_product = -1
    elif dot_product > 1:
        dot_product = 1  
    if isnan(dot_product): print (v1,v2,a1,a2,w,norm(w),det(array([v2, v1, w])))
    return 1+dot_product

def angle_cos(coords,idx):
    """ cos (alpha)+1
    """
    i,j,k=idx
    v1 = (coords[i] - coords[j]) 
    v2 = (coords[k] - coords[j]) 
    dot_product = dot(v1, v2) / (norm(v1) * norm(v2))
    if dot_product < -1:
        dot_product = -1
    elif dot_product > 1:
        dot_product = 1  
    if isnan(dot_product): print (v1,v2,a1,a2,w,norm(w),det(array([v2, v1, w])))
    return 1+dot_product

def get_dihedral(coords,idx):
    i,j,k,l=idx
    v1 = (coords[i] - coords[j]) 
    v2 = (coords[l] - coords[k])
    w = (coords[k] - coords[j])
    if det(array([v2, v1, w]))<1e-3:
        return 0
    ew = w / norm(w)
    a1 = v1 - dot(v1, ew) * ew
    a2 = v2 - dot(v2, ew) * ew
    sgn = sign(det(array([v2, v1, w])))
    sgn = sgn or 1

    dot_product = dot(a1, a2) / (norm(a1) * norm(a2))
    if dot_product < -1:
        dot_product = -1
    elif dot_product > 1:
        dot_product = 1
    phi = arccos(dot_product) * sgn    
    return phi

def bm_to_graph(BOM):
    cm=BOM>0.5
    cm_graph={}
    for i in range(len(cm)): 
        conn_list=[]
        for j in range(len(cm[i])):
            if cm[i,j]:
                conn_list.append(j)
        cm_graph[i]=conn_list
    return cm_graph

def bonds_to_graph(bonds):
    BOM=zeros((npmax(bonds)+1,npmax(bonds)+1))
    for b in bonds:
        BOM[b[0],b[1]]=1 
        BOM[b[1],b[0]]=1 
    return bm_to_graph(BOM)


def mol_integrity(idxs,molg):
    return  all([integrity(idx,molg) for idx in idxs])
def integrity(idx,molg):
    if len(idx)==2:
        if  idx[0] in molg[idx[1]]:
            return True
        else: 
            return False
    if not (idx[0] in molg[idx[1]] and idx[2] in molg[idx[1]]):
        return False
    if len(idx)==4:
           if not (idx[1] in molg[idx[2]] and idx[3] in molg[idx[2]]):
                return False 
    return (True)

def find_path(graph, start, end, path=[]):
        path = path + [start]
        if start == end:
            return path
        if not start in graph:
            return None
        for node in graph[start]:
            if node not in path:
                newpath = find_path(graph, node, end, path)
                if newpath: return newpath
        return None

def find_all_paths(graph, start, end, path=[]):
    path = path + [start]
    if start == end:
        return [path]
    if not start in graph:
        return []
    paths = []
    for node in graph[start]:
        if node not in path:
            newpaths = find_all_paths(graph, node, end, path)
            for newpath in newpaths:
                paths.append(newpath)
    return paths    

def distmat(xyzcoords):
    """ The element [i,j] contains the inverse of the Distance between atoms i and j,
        0.01 on the diagonal i==j"""
    xyzcoords=array([xyzcoords])
    extcm=vstack([xyzcoords]*xyzcoords.shape[0])
    distm=extcm-extcm.swapaxes(0,1)
    return 1/(einsum("ijk,ijk->ij",distm,distm)**.5+100*eye(xyzcoords.shape[1]))

def append_dict(dictionary,key,value):
        try: dictionary[key].append(value)
        except: dictionary[key]=[value]
def build_i_idx(idxs):
    i_idxs={}
    for n_e,idx_e in enumerate(idxs):
        try :
            i_idxs[idx_e]=n_e
            i_idxs[idx_e[::-1]]=n_e
        except:
            print(n_e,idx_e)
    return i_idxs
