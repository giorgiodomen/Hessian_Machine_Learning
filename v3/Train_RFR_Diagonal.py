#!/home/giorgio/miniconda3/envs/alchemy/bin/python

import numpy as np
import sys,os
from argparse import ArgumentParser
from joblib import dump as jl_dump
from multiprocessing import Pool
from functools import partial
from sklearn.ensemble import RandomForestRegressor
file_folder=os.path.dirname(__file__)
sys.path.append(file_folder+"/Libs")

from MakeHess_RFR import repr_Diagonal
from Repres_utils import append_dict,bonds_to_graph
from Repres_utils import CT_BOND,CT_ANGLE,CT_DIHEDRAL,CT_OUTOFPLANE,CT_PLANAR_ANGLE,\
                         CT_STRING,ICLabel2ModelPath
all_diag_coords=[CT_BOND,CT_ANGLE,CT_DIHEDRAL,CT_OUTOFPLANE,CT_PLANAR_ANGLE]



def diag_repr_wrapper(data,coordinate_type,num_processes = 4):
    chunks=np.array_split(data,num_processes)  #split mols
    pool = Pool(processes=num_processes) 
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



def save_models(dataset,coord_types,save_to,n_jobs,n_est,max_depth):
    data=[np.load(fn, allow_pickle=True) for fn in dataset]
    data=np.vstack(data)
    for coord_type in coord_types: 
        print("Training ", CT_STRING[coord_type] +'S')
        Representations={}
        Models={}
        mols=diag_repr_wrapper(data,coord_type,num_processes = n_jobs)
        # eventually train test split on mol    
        for mol in mols:  # merge dictionaries
            for ic_label in mol:
                repres=mol[ic_label]
                for r in repres:
                    append_dict(Representations,ic_label,r)
        for ic_label in Representations:
            try:
                x_train=np.array([x[0] for x in Representations[ic_label]]) 
                y_train=np.array([x[1] for x in Representations[ic_label]]) 
                rf = RandomForestRegressor(n_estimators=n_est,n_jobs=n_jobs,max_depth=max_depth)
                rf.fit(x_train,y_train)
                rf.n_jobs=1
                Models[ic_label]=rf
            except:
                for x in Representations[ic_label]:
                    print(len(x[0]))
        if not save_to.endswith('/'):
            save_to+='/'
        try:os.mkdir(save_to)
        except FileExistsError: pass
        try:os.mkdir(save_to+CT_STRING[coord_type])
        except FileExistsError: pass
        for ic_label in Models:
            jl_dump(Models[ic_label],save_to+ICLabel2ModelPath(ic_label))

if __name__ == "__main__":
    parser = ArgumentParser()
    parser.add_argument("datasets", nargs='*',help=" .npy archives of Hessians in ICs")
    parser.add_argument("-c","--coord_types", nargs='*',default=all_diag_coords,\
            help="a list of IC types for which train ML models ")
    parser.add_argument("-s","--save_to", default=file_folder+'/Saved_RFR_Models',\
                        help='where to save the models')
    parser.add_argument("-j","--n_jobs", type=int, default=3,\
                        help='Number Jobs for a parallel training')
    parser.add_argument("-e","--n_est", default=30,help='Random forest number estimators')
    parser.add_argument("-d","--max_depth", default=30,help='Random forest max_depth')
    args = parser.parse_args()
    print(args.datasets,args.coord_types,args.save_to,args.n_jobs,\
          args.n_est,args.max_depth)
    coord_types=[int(x) for x in args.coord_types]
    save_models(args.datasets,coord_types,args.save_to,args.n_jobs,\
                args.n_est,args.max_depth)