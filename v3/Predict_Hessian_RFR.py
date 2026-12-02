#!/home/giorgio/miniconda3/envs/alchemy/bin/python

from numpy import save as np_save,array,where,vstack
from scipy import sparse
import sys,os
from argparse import ArgumentParser

import time
file_folder=os.path.dirname(__file__)
sys.path.append(file_folder+"/Libs")
from Charge2Symbol import charge as sym2charge
from Constants import ang2bohr
from MakeHess_RFR import make_Hess
from parse_xtb import parse_xtb_g_ic
from Save_Hessian import save_Hessian_txt

from geometric_utils import categorize_coordinates
from geometric.internal import PrimitiveInternalCoordinates
from geometric.molecule import Molecule as gtMolecule
def fmtsign(x):
    if x<0:return('-')
    else: return(' ')


def predict_hess(xyz_file,grad_file_path,saved_models,n_jobs,output,timing_reps=1,\
                 save_hess_txt=False,save_hess_ic=False):
    f=open(output+'prediction_time','w') 
    for counter in range(timing_reps):
        t0=time.time()
        GT_mol=gtMolecule(xyz_file)
        print('mol loaded')
        bonds=array(GT_mol.bonds,dtype=(int,int))
        PICs=PrimitiveInternalCoordinates(GT_mol,True)
      #  print(PICs.Internals)
        print(len(PICs.Internals),'PICs generated')
        print(GT_mol.bonds)
        charges=[sym2charge(a) for a in GT_mol.elem]
        xyz=GT_mol.xyzs[0]*ang2bohr
        g_ic=parse_xtb_g_ic(PICs,xyz, grad_file_path)
        idxs,coord_types,Ncoords= categorize_coordinates(PICs)
        bonds_fromIC=array([idxs[i] for i in where(array(coord_types)==0)[0]],dtype=(int,int))
        bonds_joined=vstack([bonds,bonds_fromIC])
        bonds=bonds_joined
        if g_ic is not None: g_ic=g_ic[:Ncoords]
        Bmat=sparse.csc_matrix(PICs.wilsonB(xyz)[:Ncoords,:])
        
        t1=time.time()
        print("starting Make Hess function")
        Timings,h_p=make_Hess(charges,xyz,coord_types,idxs,bonds,\
                num_processes = n_jobs,path_models=saved_models)
        
    # Transforming the Hessian from iternal to Cartesian coordinates 
        t2=time.time()
        print('Prediction time IC (s):',t2-t1)
        print("Predicted H_ic, transforming it into Cartesian coordinates")

        hp_CC = Bmat.T@h_p@Bmat

        if g_ic is not None:
            i=0
            for Internal in PICs.Internals:
                i_p=Internal.second_derivative(xyz).reshape(3*xyz.shape[0], 3*xyz.shape[0])
                hp_CC+=i_p*g_ic[i]
                i+=1
                if i>=Ncoords: break    #some coordinates might be not impemented
        print(time.time()-t2, "product done")

        np_save(output+'MLhess',hp_CC)
        print(output+'MLhess')
        if save_hess_ic:
            np_save(output+'MLhess_IC',h_p)
        if   save_hess_txt:  
            save_Hessian_txt(output,hp_CC)
        tf=time.time()
        print('Total prediction time (s):',tf-t0)
        print("Time read structure:",str(t1-t0))
        print("Time IC prediction",str(t2-t1))
        print("Time transformation to CC and save",str(tf-t2))
        f.write(str(t1-t0)+' , '+str(t2-t1)+' , '+str(tf-t2)+' , '+str(tf-t0)+' , '+str(Ncoords)+'\n')
        for i,t in enumerate(Timings[1:]):
            f.write(str(t-Timings[i])+' , ')
        f.write(str(Timings[-1]-Timings[0])+'\n')
    f.close()

if __name__ == "__main__":
    parser = ArgumentParser()
    parser.add_argument("xyzfile", help=" xyz file")
    parser.add_argument("-g","--gradient", default=None,help='path to file or none')
    parser.add_argument("-sm","--saved_models", default=file_folder+'/Saved_RFR_Models',\
                        help='where the models are saved')
    parser.add_argument("-o","--output", default=None,\
                        help='where to save Hessian')
    parser.add_argument("-j","--n_jobs", default=4,help='Number Jobs')
    parser.add_argument("-t","--timing_reps", default=1,help='Number Jobs')
    parser.add_argument("-sht", "--save_hess_txt",default=False,\
                        help='Wether to save Hessian as .txt file')
    parser.add_argument("-shi", "--save_hess_ic",default=False,\
                        help='Wether to save the IC Hessian ')
    args = parser.parse_args()
    print(args.xyzfile,args.gradient,args.saved_models,args.n_jobs,args.output)
    xyzfile=os.path.realpath(args.xyzfile)
    output=args.output
    if output is None:
        output=os.path.dirname(xyzfile)
        output=os.path.realpath(output)
    else:
        output=os.path.realpath(output)
        try:os.mkdir(output)
        except FileExistsError: print('folder exists')# pass
    if not output.endswith('/'): output+='/'
    print('Hessians are to save in : ',output)
    
    predict_hess(xyzfile,args.gradient,args.saved_models,\
                 int(args.n_jobs),output,int(args.timing_reps),\
                bool(args.save_hess_txt),bool(args.save_hess_ic))
