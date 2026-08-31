#!/home/giorgio/miniconda3/envs/alchemy/bin/python

import os,sys
from argparse import ArgumentParser

from numpy import save as np_save,array as np_array
from geometric.molecule import Molecule as gtMolecule

file_folder=os.path.dirname(__file__)

sys.path.append(file_folder+"/Libs")
from parse_xtb import parse_xtb_g,parse_xtb_H

if __name__ == "__main__":
    parser = ArgumentParser()
    parser.add_argument("xtb_calc_folder",help="A folder containing \
                        one subfolder for each molecule")
    parser.add_argument("out_file",help="name of the output file \
                        where to save the parsed data")
    parser.add_argument("-xyzn","--xyz_name",default="xtbopt.xyz",help="name of the file \
                        where to save the parsed data")
    args = parser.parse_args()
    xyzn=args.xyz_name.strip()
    print(xyzn)
    xtb_calc_folder=args.xtb_calc_folder
    print (xtb_calc_folder)
    xtb_calc_folder=os.path.realpath(xtb_calc_folder)
    if not xtb_calc_folder.endswith('/'): xtb_calc_folder+='/'

    print("Reading xTB calculations in the subfolders of : ",xtb_calc_folder)
    out_file=args.out_file
    if not out_file.endswith('.npy'):
        out_file+='.npy'
    parsed_data=[]
    for fn in os.listdir(xtb_calc_folder):
        if '.' in fn: continue
        if os.path.isdir(xtb_calc_folder+fn):
            fnf=xtb_calc_folder+fn+'/'
            mol=gtMolecule(fnf+xyzn)
            grad,hess=parse_xtb_g(fnf+'gradient'),parse_xtb_H(fnf+'hessian')
            parsed_data.append([fn,mol.elem,mol.xyzs[0],grad,hess])  #  xyz is in Angstrom
    np_save(out_file,np_array(parsed_data,dtype=object))

    print("Saved parsed data in: ",os.path.realpath(out_file))