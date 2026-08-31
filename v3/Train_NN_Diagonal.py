#!/home/giorgio/miniconda3/envs/alchemy/bin/python

import numpy as np
import sys,os
from argparse import ArgumentParser
from functools import partial
import multiprocessing as mp
import jax.numpy as jnp 
from optax import adam
from flax import nnx

file_folder=os.path.dirname(__file__)
sys.path.append(file_folder+"/Libs")
from MakeHess_NN import repr_Diagonal
from Repres_utils import append_dict,bonds_to_graph,\
    CT_BOND,CT_ANGLE,CT_DIHEDRAL,CT_OUTOFPLANE,\
    CT_PLANAR_ANGLE,CT_STRING
from Neural_nets import  NN_model,train_step

all_diag_coords=[CT_BOND,CT_ANGLE,CT_DIHEDRAL,CT_OUTOFPLANE,CT_PLANAR_ANGLE]

def ICLabel2represention(ic_label):
        coord_type=ic_label[0]
        idxs=ic_label[1:]
        return CT_STRING[coord_type]+'/'+('{}_'*len(idxs)).format(*idxs)[:-1]

def diag_repr_wrapper(data,coordinate_type,num_processes = 4):
    chunks=np.array_split(data,num_processes)  #split mols
    with mp.Pool(processes=num_processes) as pool:
        representations = pool.map(partial(make_diag_repr,\
                            coordinate_type=coordinate_type), chunks )
    return  [item for list_ in representations for item in list_]

def make_diag_repr(data,coordinate_type):
    """Returns a list of dictionaries, one per molecule"""
    representations=[]
    for calc in data:
        name,charges,xyz,bonds,coord_types,idxs,q,g_ic,h_ic=calc  # HERE XYZ IS IN A0
        molg=bonds_to_graph(bonds)
        sset_coords=np.where(coord_types==coordinate_type)[0]
        rd=repr_Diagonal(sset_coords,charges,xyz,coord_types,idxs,molg) 
        #rd is a dictionary, the keys are coordinate types, values are [repr_vect,idx]
        for Vs in rd.values():
            for v in Vs:
                v[1]=h_ic[v[1],v[1]] #replace index q with the hessian element H_ic[q,q] 
        representations.append(rd)
    return representations #list of dictionaries, one per molecule



def save_models(datasets,coord_types,save_to,n_jobs):
    data=[np.load(fn, allow_pickle=True) for fn in datasets]
    data=np.vstack(data)
    for coord_type in coord_types: 
        print("Training ", CT_STRING[coord_type] +'S')
        Representations={}
        mols=diag_repr_wrapper(data,coord_type,num_processes = n_jobs)
        # eventually train test split on mol    
        for mol in mols:  # merge dictionaries
            for ic_label in mol:
                repres=mol[ic_label]
                for r in repres:
                    append_dict(Representations,ic_label,r)

        bias1,bias2,bias3,kernel1,kernel2,kernel3=[],[],[],[],[],[]
        ic_label_list=[]
        # biases and kernels are saved on the coordinate superfolder

        ic_save_path="{}/{}".format(save_to,CT_STRING[ic_label[0]])
        try:os.mkdir(ic_save_path)
        except FileExistsError: pass
        for ic_label in Representations:
            x=np.array([v[0] for v in Representations[ic_label]]) 
            y=np.array([v[1] for v in Representations[ic_label]]).reshape(-1,1)
            x,y=jnp.array(x),jnp.array(y)
            model= NN_model(ic_label[0])
            model.layer3.bias.set_value(y.mean().reshape(1))
            opt = adam(learning_rate=1e-3)
            optimizer = nnx.Optimizer(model, opt, wrt=nnx.Param)
            # Training Loop
            print("Starting basic training loop...")
            for i in range(6001):
                model, optimizer, loss = train_step(model, optimizer, x, y)
                if i % 2000 == 0:
                    print(f"Step {i}, Loss: {loss:.4f}")
            print("Basic training loop finished for model ",\
                  CT_STRING[coord_type], ic_label)
            bias1.append(model.layer1.bias.get_value())
            bias2.append(model.layer2.bias.get_value())
            bias3.append(model.layer3.bias.get_value())
            kernel1.append(model.layer1.kernel.get_value())
            kernel2.append(model.layer2.kernel.get_value())
            kernel3.append(model.layer3.kernel.get_value())
            ic_label_list.append(ic_label)

        jnp.save(ic_save_path+"/bias1",bias1)   
        jnp.save(ic_save_path+"/bias2",bias2)   
        jnp.save(ic_save_path+"/bias3",bias3)   
        jnp.save(ic_save_path+"/kernel1",kernel1)   
        jnp.save(ic_save_path+"/kernel2",kernel2)   
        jnp.save(ic_save_path+"/kernel3",kernel3)   
        np.save(ic_save_path+"/ic_label_list",ic_label_list)



if __name__ == "__main__":
    mp.set_start_method('spawn', force=True)
    parser = ArgumentParser()
    parser.add_argument("datasets", nargs='*',\
                        help=" .npy archives of Hessians in ICs")
    parser.add_argument("-c","--coord_types", nargs='*',default=all_diag_coords,\
            help="a list of IC types for which train ML models ")
    parser.add_argument("-s","--save_to", default=file_folder+'/Saved_NN_Models',\
                        help='where to save the models')
    parser.add_argument("-j","--n_jobs", type=int, default=3,help='Number Jobs')
    args = parser.parse_args()
    print(args.datasets,args.coord_types,args.save_to,args.n_jobs)
    save_to=os.path.os.path.realpath(args.save_to)
    try:os.mkdir(save_to)
    except FileExistsError: pass
    save_models(args.datasets,args.coord_types,save_to,args.n_jobs)