
from Repres_utils import bonds_to_graph,append_dict,build_i_idx,distmat,\
                        build_charg_IC,dict_of_lists_merge,sort_trail_list
from Repres_utils import CT_BOND,CT_ANGLE,CT_DIHEDRAL,CT_OUTOFPLANE,\
    CT_PLANAR_ANGLE,CT_STRING,ICLabel2ModelPath,ICLabel2ModelPath_ND
from  itertools import combinations

from numpy import array as np_array ,diag,zeros,array_split,arange,tril,logical_and,\
                                                    vstack,hstack,where,mean,any
from Representations_diagonal import build_bond_repr, build_angle_repr,build_dihedral_repr,\
                                        build_planar_repr,build_outofplane_repr

from Representations_nondiagonal import  angle_angle_consec_repr, angle_angle_adj_repr,\
    angle_angle_vert_repr,angle_bond_incl_repr,angle_bond_vertex_repr,angle_bond_contiguos_repr,\
        bond_bond_repr,oop_bond, dihedral_angle_ext,dihedral_angle_int_l,dihedral_angle_int_c,\
        planar_planar_side_vertex

from joblib import load as jl_load
from time import time
from copy import deepcopy
from multiprocessing import Pool
from functools import partial



DIAGONAL=0
NON_DIAGONAL=1

def sort_idx_diagonal(idx,coord_type,charges,molg):
    if coord_type==CT_BOND:
        i,j=idx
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
    

def multi_process_repr(charges,xyzcoords,coord_types,idxs,molg,i_idxs,diagonal,num_processes = 4):
    """Parallelize the representation generation for Diagonal and non-Diagonal terms, makes a split on 
    the coordinates and merges the dictionaries (non-Connected terms are not parallelized)"""
    chunks=[arange(len(coord_types))[i::num_processes] for i in range(num_processes)]
    pool = Pool(processes=num_processes)
    if diagonal==DIAGONAL:
        results = pool.map(partial(repr_Diagonal,charges=charges,xyzcoords=xyzcoords,\
                                   coord_types=coord_types,idxs=idxs,molg=molg) , chunks )
    elif diagonal==NON_DIAGONAL:
        results = pool.map(partial(repr_non_Diagonal,charges=charges,xyzcoords=xyzcoords,\
                coord_types=coord_types,idxs=idxs,molg=molg,i_idxs=i_idxs),chunks)    

    val_dict=results[0]
    for d in results[1:]:
        val_dict=dict_of_lists_merge(val_dict,d)

    return  val_dict

def repr_Diagonal(sset_coords,charges,xyzcoords,coord_types,idxs,molg ):
    """ Returns a dictionary in which the key represent the ICs in the format of a tuple 
     (CT_id,charges), and the values are a list of representations vectors+idx 
     [[rv1,b1],[rv2,b2],[..],...] """
    DM=distmat(xyzcoords)
    mol_d={}
    for b in sset_coords:
        idx=idxs[b]
        ct=coord_types[b]
        if len(idx)==2:
            i,j=sort_idx_diagonal(idx,CT_BOND ,charges,molg)
            ic_label=(CT_BOND,charges[i],charges[j])
            repres=build_bond_repr(charges,xyzcoords,[i,j],molg,DM)
            append_dict(mol_d,ic_label,[repres,b])
        elif len(idx)==3 and ct==CT_ANGLE:
            i,j,k=sort_idx_diagonal(idx,CT_ANGLE ,charges,molg)   
            ic_label=(CT_ANGLE,charges[i],charges[j],charges[k])
            repres=build_angle_repr(charges,xyzcoords,[i,j,k],molg,DM)
            append_dict(mol_d,ic_label,[repres,b])
        elif len(idx)==3 and ct==CT_PLANAR_ANGLE:
            i,j,k=sort_idx_diagonal(idx,CT_PLANAR_ANGLE ,charges,molg)   
            ic_label=(CT_PLANAR_ANGLE,charges[j])
            repres=build_planar_repr(charges,xyzcoords,[i,j,k],molg,DM)
            append_dict(mol_d,ic_label,[repres,b])
        elif len(idx)==4 and ct==CT_DIHEDRAL: 
            i,j,k,l=sort_idx_diagonal(idx,CT_DIHEDRAL ,charges,molg) 
            ic_label=(CT_DIHEDRAL,charges[i],charges[j],charges[k],charges[l])
            repres=build_dihedral_repr(charges,xyzcoords,(i,j,k,l),molg,DM)
            append_dict(mol_d, ic_label,[repres,b])
        elif len(idx)==4 and ct==CT_OUTOFPLANE:
            i,j,k,l=idx
            ic_label=(CT_OUTOFPLANE,charges[i])
            repres=build_outofplane_repr(charges,xyzcoords,idx,molg,DM)
            append_dict(mol_d, ic_label,[repres,b])
    return mol_d

def repr_non_Diagonal(sset_coords,charges,xyzcoords,coord_types,idxs,molg,i_idxs):
    """Returns a dictionary in which the key represent the pair of ICs in the format of a tuple 
     ("identifier",charges), and the values are a list of representations vectors+idxs 
     [[rv1,(ic_11,ic_12)],[rv2,(ic_21,ic_22)],[..],...]"""
    DM=distmat(xyzcoords)
    nd_repr={}
    for b in sset_coords:  # b index coordinate
        idx=idxs[b]
        if len(idx)==2 and coord_types[b]==CT_BOND:
        #BB_adj  V
            i,j=idx
            for k in molg[i]:  # k-i-j
                if k<=j:continue # avoid double counting
                a1,a2,a3=sort_idx_diagonal((k,i,j),CT_ANGLE,charges,molg) 
                rv=bond_bond_repr(charges,xyzcoords,(a1,a2,a3),molg,DM)
                append_dict(nd_repr, ("BB_adj",tuple(charges[x] for x in (a1,a2,a3))),\
                            [rv, (b,i_idxs[(i,k)])])
            for k in molg[j]:  # i-j-k
                if k<=i:continue # avoid double counting 
                a1,a2,a3=sort_idx_diagonal((i,j,k),CT_ANGLE,charges,molg) 
                rv=bond_bond_repr(charges,xyzcoords,(a1,a2,a3),molg,DM)
                append_dict(nd_repr, ("BB_adj",tuple(charges[x] for x in (a1,a2,a3))),\
                            [rv, (b,i_idxs[(j,k)])])
        elif len(idx)==3 and coord_types[b]==CT_ANGLE:
            i,j,k=sort_idx_diagonal(idx,CT_PLANAR_ANGLE ,charges,molg)
            #  Bond-Angle included   i=j-k  and k=j-i (switch 'i' and 'k')
            rv=angle_bond_incl_repr(charges,xyzcoords,(i,j,k),molg,DM)
            append_dict(nd_repr, ("AB_inc",tuple(charges[x] for x in (i,j,k))),[rv,(b,i_idxs[(i,j)])])
            rv=angle_bond_incl_repr(charges,xyzcoords,(k,j,i),molg,DM)
            append_dict(nd_repr, ("AB_inc",tuple(charges[x] for x in (k,j,i))),[rv,(b,i_idxs[(k,j)])])
             # Bond-Angle vertex  (i-j-k) (j-aa)
            for adj_at in set(molg[j]).difference([i,k]):
                rv=angle_bond_vertex_repr(charges,xyzcoords,(k,j,i,adj_at),molg,DM)
                append_dict(nd_repr, ("AB_vertex",tuple(charges[x] for x in (i,j,k,adj_at))),[rv,(b,i_idxs[(j,adj_at)])])
            # Bond-Angle contiguous   (i-j-k) (k-aa) & (k-j-i) (i-aa) &
            for adj_at in set(molg[k]).difference([j]):
                rv=angle_bond_contiguos_repr(charges,xyzcoords,(i,j,k,adj_at),molg,DM)
                append_dict(nd_repr, ("AB_contig",tuple(charges[x] for x in (i,j,k,adj_at))),
                            [rv,(b,i_idxs[(k,adj_at)])])
            for adj_at in set(molg[i]).difference([j]):
                rv=angle_bond_contiguos_repr(charges,xyzcoords,(k,j,i,adj_at),molg,DM)
                append_dict(nd_repr, ("AB_contig",tuple(charges[x] for x in (k,j,i,adj_at))),
                            [rv,(b,i_idxs[(i,adj_at)])])
                        
                        
            #Angle-Angle adjacent (sharing one side and vertex)
            i,j,k=idx
            for l in molg[j]:
                if l==i or l==k: continue  
                a1,a2=i,j   # the shared side of the adjacent angle is (a1-a2=i-j), a2 is the vertex
                if l>k: # avoid double counting check atomic indexes
                    a3,a4=sort_idx_diagonal((k,l),CT_BOND,charges,molg)
                    if (a1,a2,a3) in i_idxs and (a1,a2,a4) in i_idxs:
                        rv=angle_angle_adj_repr(charges,xyzcoords,(a1,a2,a3,a4),molg,DM)
                        append_dict(nd_repr, ("AA_adj",tuple(charges[x] for x in (a1,a2,a3,a4))),\
                                    [rv,(i_idxs[(a1,a2,a3)],i_idxs[(a1,a2,a4)])])
                a1,a2=k,j    # the shared side of the adjacent angle is (a1-a2 = k-j)
                if l>i:      # avoid double counting
                    a3,a4=sort_idx_diagonal((i,l),CT_BOND,charges,molg)
                    if (a1,a2,a3) in i_idxs and (a1,a2,a4) in i_idxs:
                        rv=angle_angle_adj_repr(charges,xyzcoords,(a1,a2,a3,a4),molg,DM)
                        append_dict(nd_repr, ("AA_adj",tuple(charges[x] for x in (a1,a2,a3,a4))),\
                                    [rv,(i_idxs[(a1,a2,a3)],i_idxs[(a1,a2,a4)])])
            # Angle-Angle consecutive (share one side, but not the vertex)
            i,j,k=idx
            for l in molg[i]:  # Extend from the I side (l-i-j-k)
                if l==j or l==k: continue
                if (l,i,j) not in i_idxs: continue
                if l>k and coord_types[i_idxs[(l,i,j)]]==CT_ANGLE:  #avoid double-representation with l>k
                    if charges[l]>charges[k]: a1,a2,a3,a4=l,i,j,k
                    else: a1,a2,a3,a4=k,j,i,l
                    rv=angle_angle_consec_repr(charges,xyzcoords, (a1,a2,a3,a4),molg,DM)
                    append_dict(nd_repr, ("AA_consec",tuple(charges[x] for x in (a1,a2,a3,a4))),\
                                [rv,(b,i_idxs[(l,i,j)])])
                elif coord_types[i_idxs[(l,i,j)]]==CT_PLANAR_ANGLE:  #Angle-Planar
                    rv=angle_angle_consec_repr(charges,xyzcoords,(l,i,j,k),molg,DM)
                    append_dict(nd_repr, ("AP_consec",tuple(charges[x] for x in (l,i,j,k))),\
                                [rv,(b,i_idxs[(l,i,j)])])
            for l in molg[k]: # Extend from the K side (l-k-j-i)
                if l==j or l==i: continue
                if (l,k,j) not in i_idxs: continue             
                if l>i and coord_types[i_idxs[(l,k,j)]]==CT_ANGLE:  #avoid double-counting
                    if charges[l]>charges[i]: a1,a2,a3,a4=l,k,j,i
                    else: a1,a2,a3,a4=i,j,k,l
                    rv=angle_angle_consec_repr(charges,xyzcoords,(a1,a2,a3,a4),molg,DM)
                    append_dict(nd_repr, ("AA_consec",tuple(charges[x] for x in (a1,a2,a3,a4))),\
                                [rv,(b,i_idxs[(l,k,j)])])
                elif coord_types[i_idxs[(l,k,j)]]==CT_PLANAR_ANGLE:  #Angle-Planar
                    rv=angle_angle_consec_repr(charges,xyzcoords,(l,k,j,i),molg,DM)
                    append_dict(nd_repr, ("AP_consec",tuple(charges[x] for x in (l,k,j,i))),\
                                [rv,(b,i_idxs[(l,k,j)])])
            # Angle-Angle Vertex (share only the vertex)
            i,v,j=idx
            k_l= set(molg[v]).difference((i,j))
            if len (k_l)==2:
                k,l=k_l
                if max(i,j)>max(k,l): #avoid double repres.
                    ###### angles are  (a1-v-a2) (a3-v-a4)  
                    a1,a2,a3,a4=sort_idx_Nondiagonal((i,j,k,l), "AAV",charges,molg)
                    if (a1,v,a2)  in i_idxs and (a3,v,a4) in i_idxs:              
                        rv=angle_angle_vert_repr(charges,xyzcoords,(a1,a2,a3,a4,v),molg,DM)
                        append_dict(nd_repr, ("AAV",tuple(charges[x] for x in (a1,a2,a3,a4,v))),\
                                [rv,(b,i_idxs[(k,v,l)])]) 
            
        #############   PLANAR ANGLES ###############
        elif len(idx)==3 and coord_types[b]==CT_PLANAR_ANGLE:
            # Bond-PlanarAngle adjacent V
            i,j,k=sort_idx_diagonal(idx,CT_PLANAR_ANGLE,charges,molg)
            for adj_at in molg[j]:
                if adj_at==i or adj_at==k:continue
                rv=angle_bond_vertex_repr(charges,xyzcoords,(k,j,i,adj_at),molg,DM)
                append_dict(nd_repr, ("BP_adj",tuple(charges[x] for x in (i,j,k,adj_at))),\
                            [rv,(b,i_idxs[(j,adj_at)])])
            #Bond angle included   i=j-k  and  switch 'i' and 'k'
            rv=angle_bond_incl_repr(charges,xyzcoords,(i,j,k),molg,DM)
            append_dict(nd_repr, ("BP_inc",tuple(charges[x] for x in (i,j,k))),[rv,(b,i_idxs[(i,j)])])
            rv=angle_bond_incl_repr(charges,xyzcoords,(k,j,i),molg,DM)
            append_dict(nd_repr, ("BP_inc",tuple(charges[x] for x in (k,j,i))),[rv,(b,i_idxs[(k,j)])])  
            for adj_at in molg[k]:
                if adj_at==i or adj_at==k:continue
                rv=angle_bond_contiguos_repr(charges,xyzcoords,(k,j,i,adj_at),molg,DM)
                append_dict(nd_repr, ("PB_contig",tuple(charges[x] for x in (j,k,adj_at))),\
                            [rv,(b,i_idxs[(k,adj_at)])])

            #PLANAR PLANAR adjacent
            i,j,k=idx
            for l in molg[j]:
                if l==j or l==k: continue
                a1,a2=i,j # the shared side of the adjacent angle is (a1-a2=i-j)
                if l>k: #avoid double counting
                    a3,a4=sort_idx_diagonal((k,l),CT_BOND,charges,molg)
                    if (a1,a2,a3) in i_idxs and (a1,a2,a4) in i_idxs:
                        rv=angle_angle_adj_repr(charges,xyzcoords,(a1,a2,a3,a4),molg,DM)
                        append_dict(nd_repr, ("PP_adj",tuple(charges[x] for x in (a1,a2,a3,a4))),\
                                    [rv,(i_idxs[(a1,a2,a3)],i_idxs[(a1,a2,a4)])])
                a1,a2=k,j #the shared side of the adjacent angle is (a1-a2 = k-j)
                if l>i:   #avoid double counting
                    a3,a4=sort_idx_diagonal((i,l),CT_BOND,charges,molg)
                    if (a1,a2,a3) in i_idxs and (a1,a2,a4) in i_idxs:
                        rv=angle_angle_adj_repr(charges,xyzcoords,(a1,a2,a3,a4),molg,DM)
                        append_dict(nd_repr, ("PP_adj",tuple(charges[x] for x in (a1,a2,a3,a4))),\
                                    [rv,(i_idxs[(a1,a2,a3)],i_idxs[(a1,a2,a4)])])
        # Planar-Planar consecutive
            i,j,k=idx
            molgi=set(molg[i]).difference([j,k])
            for l in molgi:  # Extend from the I side (l-i-j-k)
                if (l,i,j) not in i_idxs: continue
                if l>k and coord_types[i_idxs[(l,i,j)]]==CT_PLANAR_ANGLE:  #avoid double-representation with l>k
                    if charges[l]>charges[k]: a1,a2,a3,a4=l,i,j,k
                    else: a1,a2,a3,a4=k,j,i,l
                    rv=angle_angle_consec_repr(charges,xyzcoords, (a1,a2,a3,a4),molg,DM)
                    append_dict(nd_repr, ("PP_consec",tuple(charges[x] for x in (a1,a2,a3,a4))),\
                                [rv,(b,i_idxs[(l,i,j)])])
            molgk=set(molg[k]).difference([j,i])
            for l in molgk: # Extend from the K side (l-k-j-i)
                if (l,k,j) not in i_idxs: continue             
                if l>i and coord_types[i_idxs[(l,k,j)]]==CT_PLANAR_ANGLE:  #avoid double-counting
                    if charges[l]>charges[i]: a1,a2,a3,a4=l,k,j,i
                    else: a1,a2,a3,a4=i,j,k,l
                    rv=angle_angle_consec_repr(charges,xyzcoords,(a1,a2,a3,a4),molg,DM)
                    append_dict(nd_repr, ("PP_consec",tuple(charges[x] for x in (a1,a2,a3,a4))),\
                                [rv,(b,i_idxs[(l,k,j)])])
            for l,m in combinations(molgi,2):
               # l,m=sort_idx_diagonal((l,m),CT_BOND,charges,molg)
                if (l,i,m) in i_idxs and coord_types[i_idxs[(l,i,m)]]==CT_PLANAR_ANGLE:
                    rv=planar_planar_side_vertex(charges,xyzcoords,(k,j,i,l,m),molg,DM)
                    append_dict(nd_repr, ("PP_sv",tuple(charges[x] for x in (j,i))),\
                                [rv,(b,i_idxs[(l,i,m)])])
                elif (l,i,m) in i_idxs and coord_types[i_idxs[(l,i,m)]]==CT_ANGLE:
                    rv=planar_planar_side_vertex(charges,xyzcoords,(k,j,i,l,m),molg,DM)
                    append_dict(nd_repr, ("PA_sv",tuple(charges[x] for x in (j,i))),\
                                [rv,(b,i_idxs[(l,i,m)])])            
            for l,m in combinations(molgk,2):
               # l,m=sort_idx_diagonal((l,m),CT_BOND,charges,molg)
                if (l,k,m) in i_idxs and coord_types[i_idxs[(l,k,m)]]==CT_PLANAR_ANGLE:
                    rv=planar_planar_side_vertex(charges,xyzcoords,(i,j,k,l,m),molg,DM)
                    append_dict(nd_repr, ("PP_sv",tuple(charges[x] for x in (j,k))),\
                                [rv,(b,i_idxs[(l,k,m)])])
                elif (l,k,m) in i_idxs and coord_types[i_idxs[(l,k,m)]]==CT_ANGLE:
                    rv=planar_planar_side_vertex(charges,xyzcoords,(i,j,k,l,m),molg,DM)
                    append_dict(nd_repr, ("PA_sv",tuple(charges[x] for x in (j,k))),\
                                [rv,(b,i_idxs[(l,k,m)])])
        elif len(idx)==4 and coord_types[b]==CT_DIHEDRAL:
            i,j,k,l=idx
            if (i,j) in i_idxs:   
                rv=build_dihedral_repr(charges,xyzcoords,(i,j,k,l),molg,DM)
                append_dict(nd_repr, ("DB_arm",tuple(charges[x] for x in (i,j,k,l))),[rv,(b,i_idxs[(i,j)])])
            if (k,l) in i_idxs:
                rv=build_dihedral_repr(charges,xyzcoords,(l,k,j,i),molg,DM)
                append_dict(nd_repr, ("DB_arm",tuple(charges[x] for x in (l,k,j,i))),[rv,(b,i_idxs[(l,k)])])
            i,j,k,l=sort_idx_diagonal(idx,CT_DIHEDRAL ,charges,molg) 
            if (j,k) in i_idxs:
                rv=build_dihedral_repr(charges,xyzcoords,(i,j,k,l),molg,DM)
                append_dict(nd_repr, ("DB_core",tuple(charges[x] for x in (i,j,k,l))),[rv,(b,i_idxs[(j,k)])])
            #dihedral angle contained  (<i-j-k>-l)
            i,j,k,l=idx
            if (i,j,k) in i_idxs:   
                rv=build_dihedral_repr(charges,xyzcoords,(i,j,k,l),molg,DM)
                append_dict(nd_repr, ("DA_cont",tuple(charges[x] for x in (i,j,k,l))),[rv,(b,i_idxs[(i,j,k)])])
            l,k,j,i=idx
            if (i,j,k) in i_idxs:   
                rv=build_dihedral_repr(charges,xyzcoords,(i,j,k,l),molg,DM)
                append_dict(nd_repr, ("DA_cont",tuple(charges[x] for x in (i,j,k,l))),[rv,(b,i_idxs[(i,j,k)])])
            #dihedral_angle_ext  eg. (i-j-<k-l)-m>
            i,j,k,l=idx
            for m in molg[l]:
                if m==k or (k,l,m) not in i_idxs:continue
                a_id=i_idxs[(k,l,m)]
                rv=dihedral_angle_ext(charges,xyzcoords,(i,j,k,l,m),molg,DM)
                append_dict(nd_repr, ("DA_ext",(coord_types[b],coord_types[a_id] )),[rv,(b,a_id)])         
            l,k,j,i=idx # reverse order
            for m in molg[l]:
                if m==k or (k,l,m) not in i_idxs:continue
                a_id=i_idxs[(k,l,m)]
                rv=dihedral_angle_ext(charges,xyzcoords,(i,j,k,l,m),molg,DM)
                append_dict(nd_repr, ("DA_ext",(coord_types[b],coord_types[a_id] )),[rv,(b,a_id)]) 
            
            #dihedral_angle_int Lateral eg. (i-j-k-l) <i,j,m> and Central eg. (i-j-k-l) <m-j-k>
            i,j,k,l=idx  
            for m in molg[j]:
                if m==k or m==i or (i,j,m) not in i_idxs:continue
                a_id=i_idxs[(i,j,m)]
                rv=dihedral_angle_int_l(charges,xyzcoords,(i,j,k,l,m),molg,DM)
                append_dict(nd_repr, ("DA_int_L",(coord_types[b],coord_types[a_id])),[rv,(b,a_id)])
            for m in molg[j]:
                if m==k or m==i or (k,j,m) not in i_idxs:continue                
                a_id=i_idxs[(k,j,m)]
                rv=dihedral_angle_int_c(charges,xyzcoords,(i,j,k,l,m),molg,DM)
                append_dict(nd_repr, ("DA_int_C",(coord_types[b],coord_types[a_id])),[rv,(b,a_id)])
            # # Same from other side 
            l,k,j,i=idx  
            for m in molg[j]:
                if m==k or m==i or (i,j,m) not in i_idxs:continue
                a_id=i_idxs[(i,j,m)]
                rv=dihedral_angle_int_l(charges,xyzcoords,(i,j,k,l,m),molg,DM)
                append_dict(nd_repr, ("DA_int_L",(coord_types[b],coord_types[a_id])),[rv,(b,a_id)])
            for m in molg[j]:
                if m==k or m==i or (k,j,m) not in i_idxs:continue
                a_id=i_idxs[(k,j,m)]
                rv=dihedral_angle_int_c(charges,xyzcoords,(i,j,k,l,m),molg,DM)
                append_dict(nd_repr, ("DA_int_C",(coord_types[b],coord_types[a_id])),[np_array(rv),(b,a_id)])

        elif len(idx)==4 and coord_types[b]==CT_OUTOFPLANE:  
            i,j,k,l=idx
            if (i,j) in i_idxs:
                rv=oop_bond(charges,xyzcoords,idx,j,molg,DM)
                append_dict(nd_repr, ("OB_1",(charges[i],charges[i])),[rv,(b,i_idxs[(i,j)])])
            if (i,k) in i_idxs:
                rv=oop_bond(charges,xyzcoords,idx,k,molg,DM)
                append_dict(nd_repr, ("OB_2",(charges[i],charges[i])),[rv,(b,i_idxs[(i,k)])])
            if (i,l) in i_idxs:
                rv=oop_bond(charges,xyzcoords,idx,l,molg,DM)
                append_dict(nd_repr, ("OB_3",(charges[i],charges[i])),[rv,(b,i_idxs[(i,l)])])  
            if (j,i,k) in i_idxs and coord_types[i_idxs[(j,i,k)]]==CT_PLANAR_ANGLE:
                rv=oop_bond(charges,xyzcoords,idx,l,molg,DM)
                append_dict(nd_repr, ("OP_1",(charges[i],charges[i])),[rv,(b,i_idxs[(j,i,k)])])  
            if (j,i,l) in i_idxs and coord_types[i_idxs[(j,i,l)]]==CT_PLANAR_ANGLE:
                rv=oop_bond(charges,xyzcoords,idx,l,molg,DM)
                append_dict(nd_repr, ("OP_2",(charges[i],charges[i])),[rv,(b,i_idxs[(j,i,l)])])  
            if (l,i,k) in i_idxs and coord_types[i_idxs[(l,i,k)]]==CT_PLANAR_ANGLE:
                rv=oop_bond(charges,xyzcoords,idx,l,molg,DM)
                append_dict(nd_repr, ("OP_3",(charges[i],charges[i])),[rv,(b,i_idxs[(l,i,k)])])  
    return nd_repr


def multi_process_pred(a_dict,diagonal,num_processes = 4,path_models='./Saved_Models/'):
    K,V=list(a_dict.keys()),deepcopy(list(a_dict.values()))
    print(len(V),len(K))
    for i in range(len(V)):
        V[i].append(K[i])
    V=np_array(V,dtype=object)
    print(V.shape)
    chunks=array_split(V,num_processes)
    pool = Pool(processes=num_processes)
    if diagonal==DIAGONAL:
        print('Diagonal models loaded from:',path_models)
        pd_pf=partial(predict_Diagonal,path_models=path_models)
        results = pool.map(pd_pf,chunks)
    elif diagonal==NON_DIAGONAL:
        print('Non diagonal models loaded from:', path_models)
        pnd_pf=partial(predict_nonDiagonal,path_models=path_models)
        results = pool.map(pnd_pf,chunks)
    return  [item for list_ in results for item in list_]

def predict_Diagonal(chunk,path_models):
    if not path_models.endswith('/'):
        path_models=path_models+'/'
    preds=[]
    for rep_ic in chunk:
        rep,ic =rep_ic[:-1],rep_ic[-1]
        try:
            mod=jl_load(path_models+ICLabel2ModelPath(ic))
            mod.n_jobs=1
            preds.append([[x[1] for x in rep], mod.predict([x[0] for x in rep])])
        except:
            print('found no model',path_models+ICLabel2ModelPath(ic))
            preds.append([[x[1] for x in rep], np_array([0.02 for x in rep])])
    return preds

def predict_nonDiagonal(chunk,path_models):
    preds=[]
    for rep_ic in chunk:
        rep,ic =rep_ic[:-1],rep_ic[-1]
        try:
            mod=jl_load(path_models+ICLabel2ModelPath_ND(ic))
            mod.n_jobs=1
            preds.append([[x[1] for x in rep], mod.predict([x[0] for x in rep])])
        except:
            print("Found no model for ND coordinate: ",ic[0],ic[1],path_models+ICLabel2ModelPath_ND(ic))              
    return preds

def predict_non_Connected(chunk,path_models):
    preds=[]
    for c in chunk:
        ic,reps=c[0],c[1]
        try:
            mod=jl_load(path_models+f"Non_connected/{CT_STRING[ic[0]]}_{CT_STRING[ic[1]]}.joblib")
            mod.n_jobs=1
            preds.append((ic,mod.predict(reps)))
        except:
            print("Found no model for ND coordinate: ",path_models+\
                    f"Non_connected/{CT_STRING[ic[0]]}_{CT_STRING[ic[1]]}.joblib")            
    return preds   


def make_Hess(charges,xyzcoords,coord_types,idxs,bonds,verbose=True,\
              num_processes = 4,path_models='../Saved_Models/'):
    if path_models[-1]!='/':path_models+='/'
    mol_d={}
    molg=bonds_to_graph(bonds)
    i_idxs=build_i_idx(idxs)
    t0=time()
    N_ICs=len(idxs)
    mol_d=multi_process_repr(charges,xyzcoords,coord_types,idxs,molg,i_idxs,DIAGONAL,num_processes=num_processes)
    t1=time()
    if verbose: print(t1-t0, " diagrepres")
    HD=zeros(N_ICs)
    
    diag_predictions=multi_process_pred(mol_d,DIAGONAL,num_processes,path_models=path_models)
    for p in diag_predictions:
        for i in range(len(p[0])):
            HD[p[0][i]]=p[1][i]
    h_p= diag(HD)

    t2=time()
    if verbose: print(t2-t1, " diag pred")
    
    nd_repr=multi_process_repr(charges,xyzcoords,coord_types,idxs,molg,i_idxs,NON_DIAGONAL,\
                              num_processes = num_processes)
    t3=time()
    if verbose: print(t3-t2, " NON diag repres")

    nd_pred=multi_process_pred(nd_repr,NON_DIAGONAL,num_processes,path_models=path_models)
    for p in nd_pred:
        for i in range(len(p[0])):
            h_p[p[0][i]]=p[1][i]*2  # *2 because after we evaluate H=(H+H.T)/2

    t4=time()
    if verbose: print(t4-t3, "non diag predictions")  


    # print("Check for eventual doubleindexing")
    # print ("doubleindexing:",any(logical_and(tril(init_h,k=-1),tril(init_h.T,k=-1))))

    h_p=(h_p+h_p.T)/2 
    return [t0,t1,t2,t3,t4],h_p
