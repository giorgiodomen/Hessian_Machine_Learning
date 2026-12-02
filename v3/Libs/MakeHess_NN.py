
from Repres_utils import bonds_to_graph,append_dict,build_i_idx,distmat,\
                        dict_of_lists_merge,sort_idx_diagonal
from Repres_utils import CT_BOND,CT_ANGLE,CT_DIHEDRAL,CT_OUTOFPLANE,\
    CT_PLANAR_ANGLE,CT_STRING
from os.path import realpath
from numpy import array as np_array, diag,zeros,arange,logical_and,\
                       load as np_load, vstack,hstack,where,mean
from Representations_NN import build_bond_repr, build_angle_repr,build_dihedral_repr,\
                                        build_planar_repr,build_outofplane_repr



from time import time
import multiprocessing as mp
from multiprocessing import Pool
from functools import partial

DIAGONAL=0
NON_DIAGONAL=1

def ReLU(x):
    return x * (x > 0)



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

def predict_Diagonal(mol_d,path_models):
    if not path_models.endswith('/'):  path_models=path_models+'/'
    time_pd0=time()
    preds=[]
    models={}
    params={}
    labels={}
    for ct in [CT_BOND,CT_ANGLE,CT_DIHEDRAL,CT_OUTOFPLANE, CT_PLANAR_ANGLE]:
        ic_save_path="{}{}/".format(path_models,CT_STRING[ct])
        ic_save_path=realpath(ic_save_path)+'/'
        params[ct]=[np_load(ic_save_path+'kernel1.npy'),
                    np_load(ic_save_path+'bias1.npy'),
                    np_load(ic_save_path+'kernel2.npy'),
                    np_load(ic_save_path+'bias2.npy'),
                    np_load(ic_save_path+'kernel3.npy'),
                    np_load(ic_save_path+'bias3.npy')]
        labels[ct]=np_load(ic_save_path+'ic_label_list.npy')

    time_pd1=time()          
    for ic_label in mol_d:
      #  print(ic_label)
        ct=ic_label[0]
        rep=np_array([x[0] for x in mol_d[ic_label]])
        idxs=[x[1] for x in mol_d[ic_label]]
        try:
            n=where([all(ic_label==l) for l in labels[ct]])[0][0]
        except:
            print('found no model',path_models+str(ic_label))
            preds.append([idxs, np_array([0.02 for x in idxs])])
            continue
        kernel1=params[ct][0][n]
        bias1=params[ct][1][n]
        kernel2=params[ct][2][n]
        bias2=params[ct][3][n]
        kernel3=params[ct][4][n]
        bias3=params[ct][5][n]
        X=rep
        Ypred=(ReLU((X.dot(kernel1)+bias1).dot(kernel2)+bias2)).dot(kernel3)+bias3
#        print(rep.shape,Ypred.shape)
        preds.append([idxs,Ypred])
    time_pd2=time()
    return preds

def make_Hess(charges,xyzcoords,coord_types,idxs,bonds,B_inv=None,Bmat=None,verbose=True,\
              num_processes = 4,path_models='../Saved_Models/'):
    if path_models[-1]!='/':path_models+='/'
    mol_d={}
    molg=bonds_to_graph(bonds)
    i_idxs=build_i_idx(idxs)
    t0=time()
    N_ICs=len(idxs)
    print('N_ICs: ',N_ICs)
    mol_d=multi_process_repr(charges,xyzcoords,coord_types,idxs,molg,i_idxs,DIAGONAL,num_processes=num_processes)
    t1=time()
    if verbose: print(t1-t0, " diagrepres")
    HD=zeros(N_ICs)
    mp.set_start_method('spawn', force=True) # for Jax multiprocessing
    diag_predictions=predict_Diagonal(mol_d,path_models)
    for p in diag_predictions:
        for i in range(len(p[0])):
            HD[p[0][i]]=p[1][i]
    init_h= diag(HD)

    t2=time()
    if verbose: print(t2-t1, " diag pred")
    #print('init_h.shape',init_h.shape)
    return [t0,t1,t2],init_h
    