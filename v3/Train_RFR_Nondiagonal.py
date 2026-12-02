#!/home/giorgio/miniconda3/envs/alchemy/bin/python

import numpy as np
import sys,os,argparse
from joblib import dump as jl_dump

file_folder=os.path.dirname(__file__)
sys.path.append(file_folder+"/Libs")
from Repres_utils import append_dict,bonds_to_graph,build_i_idx
from MakeHess_RFR import repr_non_Diagonal
from Repres_utils import ICLabel2ModelPath_ND

from sklearn.ensemble import RandomForestRegressor

def save_models(datasets,save_to,n_jobs,n_est,max_depth):
    data=[np.load(fn, allow_pickle=True) for fn in datasets]
    data=np.vstack(data)
    Representations=[]
    for calc in data: 
        name,charges,xyz,bonds,coord_types,idxs,g_ic,h_ic=calc  # HERE XYZ IS IN A0
        print(len(idxs),h_ic.shape,len(idxs))
        nd_repr=repr_non_Diagonal(np.arange(len(idxs)),charges,xyz,coord_types,idxs,\
                                  bonds_to_graph(bonds),build_i_idx(idxs))
        Representations.append([nd_repr,h_ic])
        print('made representation for molecule: ',name)
    Xvals={}
    Yvals={}
    for mol in Representations:
        repres,h_ic=mol
        for label in repres:
            for rv_idx in repres[label]:
                rv,idx=rv_idx
                append_dict(Xvals,label,rv)
                append_dict(Yvals,label,h_ic[idx])
    for key in Xvals:
        try:
            x_train,y_train=np.array(Xvals[key]),np.array(Yvals[key])
        except:
            print(key)
            continue
        rf = RandomForestRegressor(n_estimators=n_est,n_jobs=n_jobs,max_depth=max_depth)
        rf.fit(x_train, y_train)
        rf.n_jobs=1
        try:os.mkdir("{}/{}".format(save_to,key[0]))
        except FileExistsError: pass
        jl_dump(rf,"{}/".format(save_to)+ ICLabel2ModelPath_ND(key))
        print('saved model in {}/'.format(save_to)+ ICLabel2ModelPath_ND(key))




if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("datasets", nargs='*',help=" .npy archives of Hessians in ICs")
    parser.add_argument("-s","--save_to", default=file_folder+'/Saved_RFR_Models',\
                        help='where to save the models')
    parser.add_argument("-j","--n_jobs", default=3,type=int,help='Number Jobs')
    parser.add_argument("-e","--n_est", default=10,type=int,help='Random forest number estimators')
    parser.add_argument("-d","--max_depth", default=8,type=int,help='Random forest max_depth')
    args = parser.parse_args()
    print(args.datasets,args.save_to,args.n_jobs,args.n_est,args.max_depth)
    try:os.mkdir(args.save_to)
    except FileExistsError: pass
    save_models(args.datasets,args.save_to,args.n_jobs,args.n_est,args.max_depth)
