#!/home/giorgio/miniconda3/envs/alchemy/bin/python

from argparse import ArgumentParser
import numpy as np
import os,sys
file_folder=os.path.dirname(__file__)
sys.path.append(file_folder+"/Libs")
from Constants import ang2bohr
from Charge2Symbol import charge
from geometric.internal import PrimitiveInternalCoordinates
from geometric_utils import categorize_coordinates
from Repres_utils import CT_BOND
from geometric.molecule import Molecule as gtMolecule

def hess_2_ic(calc):
        name,elements,xyz,g,H=calc  # xyz in Angstrom, to be converted to AU
        xyz_b=xyz*ang2bohr
        atcharges=[charge(e) for e in elements]
        GT_mol=gtMolecule()
        GT_mol.Data['elem'],GT_mol.Data['xyzs'],GT_mol.Data['comms']=elements,[xyz],['']
        GT_mol.build_topology(force_bonds=True)
        #bonds=np.array(GT_mol.bonds,dtype=(int,int))
        PICs=PrimitiveInternalCoordinates(GT_mol,True)
        h_ic=PICs.calcHess(xyz_b, g.flatten(), H)
        g_ic = PICs.calcGrad(xyz_b, g.flatten())
        idxs,coord_types,Ncoords= categorize_coordinates(PICs,xyz_b)
        g_ic,h_ic=g_ic[:Ncoords],h_ic[:Ncoords,:Ncoords]
        coord_types=np.array(coord_types)
        bonds=np.array(idxs, dtype=object)[np.where(coord_types==CT_BOND)[0]]
        bonds=list(bonds)
        return [name,atcharges,xyz_b,bonds,coord_types,idxs,g_ic,h_ic]

def file_2_ic(fp,IC_data):
    """ fp: (str) full path to file.
    Parse a .npy file containing a list of molecular data
     in the format   [name,xyz,elements,g,H]
     name: (str) the name of the molecule 
     xyz: (array 3*N_atm) nuclear coordinates (in Angstrom)
     elements:(str N_atm) a list of atomic symbols
     g (float array 3*N_atm ) the geometrical gradient (a.u.) 
     H (float array (3*N_atm,3*N_atm) ) the geometrical Hessian (a.u.)
    """
    mols_cc=np.load(fp,allow_pickle=True)
    mols_ic=[]
    for calc in mols_cc[:]:
        mols_ic.append(hess_2_ic(calc))
    fn=fp.split('/')[-1][:-4]
    np.save(IC_data, np.array(mols_ic,dtype=object))    
    print('IC data saved in ',os.path.realpath(IC_data))


if __name__ == "__main__":
    parser = ArgumentParser()
    parser.add_argument("cartesian_data",help="A .npy file containing for every mol\
                        [name, elements, xyz(Ang), g, H] ")
    parser.add_argument("IC_data",help="the file where to save the transformed data")
    args = parser.parse_args()
    cartesian_data,IC_data=args.cartesian_data,args.IC_data
    if not cartesian_data.endswith('.npy'):
        cartesian_data+='.npy'
    if not IC_data.endswith('.npy'):
        IC_data+='.npy'
    if os.path.exists(cartesian_data):
        print('Reading Cartesian data in:  '+os.path.realpath(cartesian_data))
        file_2_ic(cartesian_data,IC_data)
    else:
        print('Can not find Cartesian data in:  '+os.path.realpath(cartesian_data))