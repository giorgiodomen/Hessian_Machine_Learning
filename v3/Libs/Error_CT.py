from Repres_utils import bonds_to_graph,append_dict,build_i_idx, ordered_charges,distmat,\
                        build_charg_IC,dict_of_lists_merge
from Repres_utils import CT_BOND,CT_ANGLE,CT_DIHEDRAL,CT_OUTOFPLANE,CT_PLANAR_ANGLE
from Charge2Symbol import charge as sym2charge
from Constants import ang2bohr

from numpy import array as np_array ,abs as np_abs,vstack,hstack,where
from numpy.linalg import norm
from copy import deepcopy

from multiprocessing import Pool
from functools import partial
from geometric.internal import PrimitiveInternalCoordinates
from geometric_utils import categorize_coordinates
from geometric.molecule import Molecule as gtMolecule
from numpy import load
from parse_xtb import parse_xtb_H,parse_xtb_g
def error_Calc(path):
    if path.endswith('/'):
        path.strip('/')
    xyz_file=(path+'/xtbopt.xyz')
    ML_hess=load(path+'/MLhess_IC.npy')
    Hess_CC=parse_xtb_H(path+'/hessian')
    grad=parse_xtb_g(path+'/gradient')
    return error_Hess(xyz_file,ML_hess,Hess_CC,grad)

def error_Hess(xyz_file,ML_hess,Hess_CC,grad=None):
    GT_mol=gtMolecule(xyz_file)
    bonds=np_array(GT_mol.bonds,dtype=(int,int))
    PICs=PrimitiveInternalCoordinates(GT_mol,True)
    charges=[sym2charge(a) for a in GT_mol.elem]
    xyz=GT_mol.xyzs[0]*ang2bohr
    if grad is not None: g_ic = PICs.calcGrad(xyz, grad.flatten())
    else: g_ic=None
    idxs,coord_types,Ncoords= categorize_coordinates(PICs)
    Bmat=PICs.wilsonB(xyz)
    Bmat=Bmat[:Ncoords,:]
    Hess_IC=PICs.calcHess(xyz,grad.flatten(),Hess_CC)


#routine Hessian
    values_d={}
    molg=bonds_to_graph(bonds)
    i_idxs=build_i_idx(idxs)
    for b in range(Ncoords):
        idx=idxs[b]
        ct=coord_types[b]
        if len(idx)==2:
            i,j=idx
            if not ordered_charges([charges[x] for x in molg[i]],[charges[x] for x in molg[j]] ):i,j=j,i
            if len (molg[j])<len(molg[i]): i,j=j,i # Hybridization I>J
            if charges[i]<charges[j]: i,j=j,i  # assert charge_i>charge_j
            ic_label=(CT_BOND,charges[i],charges[j])
            append_dict(values_d,ic_label,(ML_hess[b,b],Hess_IC[b,b]))
        elif len(idx)==3 and ct==CT_ANGLE:
            i,j,k=idx
            if not ordered_charges([charges[x] for x in molg[i]],[charges[x] for x in molg[k]]):i,k=k,i
            if len (molg[k])<len(molg[i]): i,k=k,i  # ensure Hybridization I > K
            if charges[i]<charges[k]: i,k=k,i   #ensure Z_i>=Z_k        
            ic_label=(CT_ANGLE,charges[i],charges[j],charges[k])
            append_dict(values_d,ic_label,(ML_hess[b,b],Hess_IC[b,b]))
        elif len(idx)==3 and ct==CT_PLANAR_ANGLE:
            i,j,k=idx
            ic_label=(CT_PLANAR_ANGLE,charges[j])
            if charges[i]<charges[k]: i,k=k,i   #ensure Z_i>=Z_k
            append_dict(values_d,ic_label,(ML_hess[b,b],Hess_IC[b,b]))

        elif len(idx)==4 and ct==CT_DIHEDRAL: 
            i,j,k,l=idx
            if charges[j]<charges[k] or (charges[j]==charges[k] and charges[i]<charges[l]): i,j,k,l=l,k,j,i 
            ic_label=(CT_DIHEDRAL,charges[i],charges[j],charges[k],charges[l])
            append_dict(values_d, ic_label,(ML_hess[b,b],Hess_IC[b,b]))

        elif len(idx)==4 and ct==CT_OUTOFPLANE:
            i,j,k,l=idx
            ic_label=(CT_OUTOFPLANE,charges[i])
            append_dict(values_d, ic_label,(ML_hess[b,b],Hess_IC[b,b]))
    #return values_d
    #### Non diagonal errors
    values_nd={}
    rv=0
    for b in range(Ncoords):  # b index coordinate
        idx=idxs[b]
        if len(idx)==2:
            i,j=idx
        #BB_adj  V
            molgi=molg[i].copy()
            molgj=molg[j].copy()
            for k in molgi:  #k-i-j
                a2=i
                if k<=j:continue # avoid double counting
                if charges[k]>=charges[j]: a1,a3=k,j
                else: a1,a3=j,k
                append_dict(values_nd, ("BB_adj",tuple(charges[x] for x in (a1,a2,a3))),\
                            [rv, (b,i_idxs[(i,k)])])
            for k in molgj:  #i-j-k
                a2=j
                if k<=i:continue # avoid double counting 
                if charges[i]>=charges[k]:a1,a3=i,k
                else: a1,a3=k,i
                append_dict(values_nd, ("BB_adj",tuple(charges[x] for x in (a1,a2,a3))),\
                            [rv, (b,i_idxs[(j,k)])])
        elif len(idx)==3 and coord_types[b]==CT_ANGLE:
            # Bond-Angle adjacent V
            i,j,k=idx
            if charges[i]<charges[k]: i,k=k,i  # charge i> charge k
            for adj_at in molg[j]:
                if adj_at==i or adj_at==k: continue
                append_dict(values_nd, ("AB_vertex",tuple(charges[x] for x in (i,j,k,adj_at))),[rv,(b,i_idxs[(j,adj_at)])])

            #  Bond-Angle included   i=j-k  and switch 'i' and 'k'
            append_dict(values_nd, ("AB_inc",tuple(charges[x] for x in (i,j,k))),[rv,(b,i_idxs[(i,j)])])
            append_dict(values_nd, ("AB_inc",tuple(charges[x] for x in (k,j,i))),[rv,(b,i_idxs[(k,j)])])

            #Angle-Angle adjacent (sharing one side and vertex)
            i,j,k=idx
            for l in molg[j]:
                if l ==i or l==k: continue
                a1,a2=i,j   # the shared side of the adjacent angle is (a1-a2=i-j), a2 is the vertex
                if l>k:     # avoid double counting check atomic indexes
                    if charges[l]>charges[k]: a3,a4=l,k
                    else: a3,a4=k,l
                    if (a1,a2,a3) in i_idxs and (a1,a2,a4) in i_idxs:
                        append_dict(values_nd, ("AA_adj",tuple(charges[x] for x in (a1,a2,a3,a4))),\
                                    [rv,(i_idxs[(a1,a2,a3)],i_idxs[(a1,a2,a4)])])
                a1,a2=k,j    # the shared side of the adjacent angle is (a1-a2 = k-j)
                if l>i:      # avoid double counting
                    if charges[l]>charges[i]: a3,a4=l,i
                    else: a3,a4=i,l
                    if (a1,a2,a3) in i_idxs and (a1,a2,a4) in i_idxs:
                        append_dict(values_nd, ("AA_adj",tuple(charges[x] for x in (a1,a2,a3,a4))),\
                                    [rv,(i_idxs[(a1,a2,a3)],i_idxs[(a1,a2,a4)])])
            # Angle-Angle consecutive (share one side, but not the vertex)
            i,j,k=idx
            for l in molg[i]:  # Extend from the I side (l-i-j-k)
                if l==j or l==k: continue
                if (l,i,j) not in i_idxs: continue
                if l>k and coord_types[i_idxs[(l,i,j)]]==CT_ANGLE:  #avoid double-representation with l>k
                    if charges[l]>charges[k]: a1,a2,a3,a4=l,i,j,k
                    else: a1,a2,a3,a4=k,j,i,l
                    append_dict(values_nd, ("AA_consec",tuple(charges[x] for x in (a1,a2,a3,a4))),\
                                [rv,(b,i_idxs[(l,i,j)])])
                elif coord_types[i_idxs[(l,i,j)]]==CT_PLANAR_ANGLE:  #Angle-Planar
                    append_dict(values_nd, ("AP_consec",tuple(charges[x] for x in (l,i,j,k))),\
                                [rv,(b,i_idxs[(l,i,j)])])
            for l in molg[k]: # Extend from the K side (l-k-j-i)
                if l==j or l==i: continue
                if (l,k,j) not in i_idxs: continue             
                if l>i and coord_types[i_idxs[(l,k,j)]]==CT_ANGLE:  #avoid double-counting
                    if charges[l]>charges[i]: a1,a2,a3,a4=l,k,j,i
                    else: a1,a2,a3,a4=i,j,k,l
                    append_dict(values_nd, ("AA_consec",tuple(charges[x] for x in (a1,a2,a3,a4))),\
                                [rv,(b,i_idxs[(l,k,j)])])
                elif coord_types[i_idxs[(l,k,j)]]==CT_PLANAR_ANGLE:  #Angle-Planar
                    append_dict(values_nd, ("AP_consec",tuple(charges[x] for x in (l,k,j,i))),\
                                [rv,(b,i_idxs[(l,k,j)])])
            # Angle-Angle Vertex (share only the vertex)
            i,v,j=idx
            k_l= set(molg[v]).difference((i,j))
            if len (k_l)==2: 
                k,l=k_l
                if max(i,j)>max(k,l): #avoid double repres.
                    ###### angles are  (a1-v-a2) (a3-v-a4)  
                    ##### Atoms are symmetric, we order them by charge c1=>c2, c1=>c3 c3=>c4
                    ang_ij,ang_kl=[[charges[i],i],[charges[j],j]],[[charges[k],k],[charges[l],l]]
                    ang_ij.sort(reverse=True)
                    ang_kl.sort(reverse=True)
                    ang12_s=[ang_ij,ang_kl]
                    ang12_s.sort(reverse=True,key= lambda x:(x[0][0],x[1][0]))
                    a1,a2=ang12_s[0][0][1],ang12_s[0][1][1]
                    a3,a4=ang12_s[1][0][1],ang12_s[1][1][1]
                    if (a1,v,a2)  in i_idxs and (a3,v,a4) in i_idxs:              
                        append_dict(values_nd, ("AAV",tuple(charges[x] for x in (a1,a2,a3,a4,v))),\
                                [rv,(b,i_idxs[(k,v,l)])]) 
            
        #############   PLANAR ANGLES ###############
        elif len(idx)==3 and coord_types[b]==CT_PLANAR_ANGLE:
            # Bond-PlanarAngle adjacent V
            i,j,k=idx
            if charges[i]<charges[k]: i,k=k,i  #charge i> charge k
            for adj_at in molg[j]:
                if adj_at==i or adj_at==k:continue
                append_dict(values_nd, ("BP_adj",tuple(charges[x] for x in (i,j,k,adj_at))),\
                            [rv,(b,i_idxs[(j,adj_at)])])
            #Bond angle included   i=j-k  and  switch 'i' and 'k'
            append_dict(values_nd, ("BP_inc",tuple(charges[x] for x in (i,j,k))),[rv,(b,i_idxs[(i,j)])])
            append_dict(values_nd, ("BP_inc",tuple(charges[x] for x in (k,j,i))),[rv,(b,i_idxs[(k,j)])])
            #Angle Angle adjacent
            i,j,k=idx
            for l in molg[j]:
                if l==j or l==k: continue
                a1,a2=i,j # the shared side of the adjacent angle is (a1-a2=i-j)
                if l>k: #avoid double counting
                    if charges[l]>charges[k]: a3,a4=l,k
                    else: a3,a4=k,l
                    if (a1,a2,a3) in i_idxs and (a1,a2,a4) in i_idxs:
                        append_dict(values_nd, ("PP_adj",tuple(charges[x] for x in (a1,a2,a3,a4))),\
                                    [rv,(i_idxs[(a1,a2,a3)],i_idxs[(a1,a2,a4)])])
                a1,a2=k,j #the shared side of the adjacent angle is (a1-a2 = k-j)
                if l>i:   #avoid double counting
                    if charges[l]>charges[i]: a3,a4=l,i
                    else: a3,a4=i,l
                    if (a1,a2,a3) in i_idxs and (a1,a2,a4) in i_idxs:
                        append_dict(values_nd, ("PP_adj",tuple(charges[x] for x in (a1,a2,a3,a4))),\
                                    [rv,(i_idxs[(a1,a2,a3)],i_idxs[(a1,a2,a4)])])
        # Planar-Planar consecutive
            i,j,k=idx
            for l in molg[i]:  # Extend from the I side (l-i-j-k)
                if l==j or l==k: continue
                if (l,i,j) not in i_idxs: continue
                if l>k and coord_types[i_idxs[(l,i,j)]]==CT_PLANAR_ANGLE:  #avoid double-representation with l>k
                    if charges[l]>charges[k]: a1,a2,a3,a4=l,i,j,k
                    else: a1,a2,a3,a4=k,j,i,l
                    append_dict(values_nd, ("PP_consec",tuple(charges[x] for x in (a1,a2,a3,a4))),\
                                [rv,(b,i_idxs[(l,i,j)])])

            for l in molg[k]: # Extend from the K side (l-k-j-i)
                if l==j or l==i: continue
                if (l,k,j) not in i_idxs: continue             
                if l>i and coord_types[i_idxs[(l,k,j)]]==CT_PLANAR_ANGLE:  #avoid double-counting
                    if charges[l]>charges[i]: a1,a2,a3,a4=l,k,j,i
                    else: a1,a2,a3,a4=i,j,k,l
                    append_dict(values_nd, ("PP_consec",tuple(charges[x] for x in (a1,a2,a3,a4))),\
                                [rv,(b,i_idxs[(l,k,j)])])

        elif len(idx)==4 and coord_types[b]==CT_DIHEDRAL:
            i,j,k,l=idx
            if (i,j) in i_idxs:   
                append_dict(values_nd, ("DB_arm",tuple(charges[x] for x in (i,j,k,l))),[rv,(b,i_idxs[(i,j)])])
            if (k,l) in i_idxs:
                append_dict(values_nd, ("DB_arm",tuple(charges[x] for x in (l,k,j,i))),[rv,(b,i_idxs[(l,k)])])
            if charges[l]>charges[i] or (charges[i]==charges[l] and charges[k]>charges[j]):
                i,j,k,l=l,k,j,i
            if (j,k) in i_idxs:
                append_dict(values_nd, ("DB_core",tuple(charges[x] for x in (i,j,k,l))),[rv,(b,i_idxs[(j,k)])])
            #dihedral angle contained  (<i-j-k>-l)
            i,j,k,l=idx
            if (i,j,k) in i_idxs:   
                append_dict(values_nd, ("DA_cont",tuple(charges[x] for x in (i,j,k,l))),[rv,(b,i_idxs[(i,j,k)])])
            l,k,j,i=idx
            if (i,j,k) in i_idxs:   
                append_dict(values_nd, ("DA_cont",tuple(charges[x] for x in (i,j,k,l))),[rv,(b,i_idxs[(i,j,k)])])
            #dihedral_angle_ext  eg. (i-j-<k-l)-m>
            i,j,k,l=idx
            for m in molg[l]:
                if m==k or (k,l,m) not in i_idxs:continue
                a_id=i_idxs[(k,l,m)]
                append_dict(values_nd, ("DA_ext",(coord_types[b],coord_types[a_id] )),[rv,(b,a_id)])         
            l,k,j,i=idx # reverse order
            for m in molg[l]:
                if m==k or (k,l,m) not in i_idxs:continue
                a_id=i_idxs[(k,l,m)]
                append_dict(values_nd, ("DA_ext",(coord_types[b],coord_types[a_id] )),[rv,(b,a_id)]) 
            
            #dihedral_angle_int Lateral eg. (i-j-k-l) <i,j,m> and Central eg. (i-j-k-l) <m-j-k>
            i,j,k,l=idx  
            for m in molg[j]:
                if m==k or m==i or (i,j,m) not in i_idxs:continue
                a_id=i_idxs[(i,j,m)]
                append_dict(values_nd, ("DA_int_L",(coord_types[b],coord_types[a_id])),[rv,(b,a_id)])
            for m in molg[j]:
                if m==k or m==i or (k,j,m) not in i_idxs:continue                
                a_id=i_idxs[(k,j,m)]
                append_dict(values_nd, ("DA_int_C",(coord_types[b],coord_types[a_id])),[rv,(b,a_id)])
            # # Same from other side 
            l,k,j,i=idx  
            for m in molg[j]:
                if m==k or m==i or (i,j,m) not in i_idxs:continue
                a_id=i_idxs[(i,j,m)]
                append_dict(values_nd, ("DA_int_L",(coord_types[b],coord_types[a_id])),[rv,(b,a_id)])
            for m in molg[j]:
                if m==k or m==i or (k,j,m) not in i_idxs:continue
                a_id=i_idxs[(k,j,m)]
                append_dict(values_nd, ("DA_int_C",(coord_types[b],coord_types[a_id])),[np_array(rv),(b,a_id)])

        elif len(idx)==4 and coord_types[b]==CT_OUTOFPLANE:  
            i,j,k,l=idx
            if (i,j) in i_idxs:
                append_dict(values_nd, ("OB_1",(charges[i],charges[i])),[rv,(b,i_idxs[(i,j)])])
            if (i,k) in i_idxs:
                append_dict(values_nd, ("OB_2",(charges[i],charges[i])),[rv,(b,i_idxs[(i,k)])])
            if (i,l) in i_idxs:
                append_dict(values_nd, ("OB_3",(charges[i],charges[i])),[rv,(b,i_idxs[(i,l)])]) 
    NDREP_VALS=deepcopy(list(values_nd.values()))
    for value in values_nd.values():
        for it in value:
            i,j=it[1]
            it[0]=ML_hess[i,j]
            it[1]=Hess_IC[i,j]
    
    values_nc={}
    IC_charges=build_charg_IC(charges,idxs,coord_types)    
    repr_coords_idxs=set()
    for ct in NDREP_VALS:
        for v in ct:
            repr_coords_idxs.add(v[1])
            repr_coords_idxs.add((v[1][1],v[1][0]))


    for t1 in [CT_BOND,CT_ANGLE,CT_DIHEDRAL,CT_OUTOFPLANE,CT_PLANAR_ANGLE]:   
        for t2 in [CT_BOND,CT_ANGLE,CT_DIHEDRAL,CT_OUTOFPLANE,CT_PLANAR_ANGLE]:   
            r_idxs=[]
            for i in where(coord_types==t1)[0]: 
                for j in where(coord_types[:i]==t2)[0]: # ensuring i>j,avoids double representation
                    if not (i,j) in repr_coords_idxs: #(i,j) not predicted as local non-diagonal 
                        r_idxs.append(((i,j)))    
            r_idxs=np_array(r_idxs).T
            if r_idxs.shape[0]==0: continue
            if t2>=t1:  #happens before
                values_nc[(t1,t2)]=[ML_hess[r_idxs[0],r_idxs[1]],Hess_IC[r_idxs[0],r_idxs[1]]]
            else:
                t1o=t1
                t1,t2=t2,t1
                if (t1,t2) not in values_nc:
                    values_nc[(t1,t2)]=[ML_hess[r_idxs[1],r_idxs[0]],Hess_IC[r_idxs[1],r_idxs[0]]]
                else: #append to existing repres
                    values_nc[(t1,t2)]=hstack([values_nc[(t1,t2)],\
                    [ML_hess[r_idxs[1],r_idxs[0]],Hess_IC[r_idxs[1],r_idxs[0]]]])
                t1=t1o



    return values_d,values_nd,values_nc


def repr_non_connected(B_inv,Bmat,coord_dist,IC_charges,coord_types,NDP_vals):
    """Return a dictionary (nc_repr), the keys are pair of  (CT1,CT2) """
    nc_repr={}
    repr_coords_idxs=set()
    repr_coords_idxs_L=[]
    Debug_counter=0
    for ct in NDP_vals:
        for v in ct:
            repr_coords_idxs.add(v[1])
            repr_coords_idxs_L.append([v[1][0],v[1][1]])
            repr_coords_idxs.add((v[1][1],v[1][0]))
            if ([v[1][1],v[1][0]]) in repr_coords_idxs_L:
                Debug_counter+=1
    print("Debug_counter:",Debug_counter,len(repr_coords_idxs_L),len(repr_coords_idxs_L)*2,len(repr_coords_idxs))
    print(np_array(repr_coords_idxs_L).T)
    BBinv=Bmat@B_inv    #einsum('ik,kj->ij',Bmat,B_inv)
    B_inv2=B_inv.T@B_inv    #einsum('ki,kj->ij',B_inv,B_inv)
    B2=Bmat@Bmat.T     #einsum('ik,jk->ij',Bmat,Bmat)
    # len_i=np_array([len(i) for i in idxs])  

    for t1 in [CT_BOND,CT_ANGLE,CT_DIHEDRAL,CT_OUTOFPLANE,CT_PLANAR_ANGLE]:   
        for t2 in [CT_BOND,CT_ANGLE,CT_DIHEDRAL,CT_OUTOFPLANE,CT_PLANAR_ANGLE]:   
            r_idxs=[]
            for i in where(coord_types==t1)[0]: 
                for j in where(coord_types[:i]==t2)[0]: # ensuring i>j,avoids double representation
                    if not (i,j) in repr_coords_idxs: #(i,j) not predicted as local non-diagonal 
                        r_idxs.append(((i,j)))    
            r_idxs=np_array(r_idxs).T
            if r_idxs.shape[0]==0: continue
            if t2>=t1:  #happens before
                nc_repr[(t1,t2)]=(r_idxs,\
                np_array([*[x for x in IC_charges],BBinv,B_inv2,B2,coord_dist])[:,r_idxs[0],r_idxs[1]].T)
             #   print(t1,t2,nc_repr[(t1,t2)][0].shape,nc_repr[(t1,t2)][1].shape)
            else:
                t1o=t1
                t1,t2=t2,t1
                if (t1,t2) not in nc_repr:
                    nc_repr[(t1,t2)]=(vstack([r_idxs[1],r_idxs[0]]),\
            np_array([*[x for x in IC_charges],BBinv,B_inv2,B2,coord_dist])[:,r_idxs[1],r_idxs[0]].T)
                else: #append to existing repres
                    nc_repr[(t1,t2)]=(hstack([nc_repr[(t1,t2)][0],\
                    vstack([r_idxs[1],r_idxs[0]])]),vstack([nc_repr[(t1,t2)][1],\
            np_array([*[x for x in IC_charges],BBinv,B_inv2,B2,coord_dist])[:,r_idxs[1],r_idxs[0]].T ])) 
                  #  print(t1,t2,nc_repr[(t1,t2)][0].shape,nc_repr[(t1,t2)][1].shape)
                t1=t1o
    return nc_repr



