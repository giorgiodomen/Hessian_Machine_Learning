from numpy import array
from Repres_utils import dihedral_cos,angle_cos


def sort_trail_list(a_list,fix_len=4):
    """Sort and adds trailing zeros to an input list"""
    a_list.sort(reverse=True)
    a_list=[i for sl in a_list for i in sl] #flatten
    while len(a_list)>fix_len: #shorten if too long
        a_list.pop()
    while len(a_list)<fix_len: #trail 0 if too short
        a_list.append(0)
    return a_list


def bond_edge_env(i,j,molg,charges,DM,xyzcoords):
    env_i=[]
    for k in set(molg[i]).difference([j]):
        molgk=set(molg[k]).difference([i])
        env_k=[charges[k],len(molgk),DM[k,i],angle_cos(xyzcoords,(j,i,k))]
        adj_k=[[charges[kn],DM[kn,k],angle_cos(xyzcoords,(i,k,kn)),dihedral_cos(xyzcoords,(j,i,k,kn))] for kn in molgk]
        adj_k=sort_trail_list(adj_k,3*4)
        env_i.append(env_k+adj_k)
    return sort_trail_list(env_i,3*(4+3*4))

def build_bond_repr(charges,xyzcoords,idx,molg,DM):
    i,j=idx
    bond_repr=[DM[i,j],len(molg[i]),len(molg[j])]
    # bond_repr.extend(bond_edge_env(i,j,molg,charges,DM,xyzcoords))
    # if charges[j]!=1:
    #     bond_repr+=bond_edge_env(j,i,molg,charges,DM,xyzcoords)
    return array(bond_repr)


def build_angle_repr(charges,xyzcoords,idx,molg,DM):
    i,j,k=idx
    bonds_angle=[DM[i,j],DM[j,k],angle_cos(xyzcoords,(i,j,k)),len(molg[i]),len(molg[k])]  
    # molgj=set(molg[j]).difference([k,i])
    # env_j=[]
    # for a1 in molgj:  
    #     env_j.append([charges[a1],DM[a1,j],angle_cos(xyzcoords,(k,j,a1)),dihedral_cos(xyzcoords,(i,j,k,a1))]) 
    #     molga1=set(molg[a1]).difference([j])
    #     env_a1=[]
    #     for atom in molga1:
    #         env_a1.append([charges[atom], DM[atom,a1],\
    #                     angle_cos(xyzcoords,(j,a1,atom)),dihedral_cos(xyzcoords,(i,j,a1,atom))])
    #     env_j[-1].extend(sort_trail_list(env_a1,3*4) ) 
    # env_j=sort_trail_list(env_j,2*(4+3*4))
    # env_k=[]
    # if charges[k] !=1:  # non H 
    #     molgk=set(molg[k]).difference([j])
    #     for atom in molgk:
    #             env_k.append([charges[atom],DM[atom,k],\
    #                             angle_cos(xyzcoords,(j,k,atom)),dihedral_cos(xyzcoords,(i,j,k,atom))])
    #     env_k=sort_trail_list(env_k,3*4)
    # env_i=[]
    # if charges[i] !=1:  # non H 
    #     molgi=set(molg[i]).difference([j])
    #     for atom in molgi:
    #         env_i.append([charges[atom],DM[atom,i],angle_cos(xyzcoords,(j,i,atom)),\
    #                             dihedral_cos(xyzcoords, (k,j,i,atom))] )
    #     env_i=sort_trail_list(env_i,3*4)
    return array([*bonds_angle])#,*env_j,*env_i,*env_k])


def build_planar_repr(charges,xyzcoords,idx,molg,DM):
    i,j,k=idx
    angle_charges=[charges[i],charges[k],len(molg[i]),len(molg[k])]
    bonds_angle=[DM[i,j],DM[j,k],angle_cos(xyzcoords,(i,j,k))]  
    # env_j=[]
    # for atom in set(molg[j]).difference((k,i)):
    #     env_j=[charges[atom],DM[atom,j],angle_cos(xyzcoords,(i,j,atom)),angle_cos(xyzcoords,(k,j,atom))]
    # molgk=set(molg[k]).difference([j])
    # env_k=[]
    # if charges[k]!=1:
    #     for atom in molgk:
    #             env_k.append([charges[atom],DM[atom,k],angle_cos(xyzcoords,(j,k,atom)),\
    #                             dihedral_cos(xyzcoords, (i,j,k,atom))])
    # env_k=sort_trail_list(env_k,3*4)
    # molgi=set(molg[i]).difference([j])
    # env_i=[]
    # if charges[i]!=1:
    #     for atom in molgi:
    #             env_i.append([charges[atom],DM[atom,i],angle_cos(xyzcoords,(j,i,atom)),\
    #                         dihedral_cos(xyzcoords, (k,j,i,atom))] )
    # env_i=sort_trail_list(env_i,3*4)
    return array([*angle_charges,*bonds_angle])#,*env_j,*env_i,*env_k])


def build_dihedral_repr(charges,xyzcoords,idx,molg,DM):
    i,j,k,l=idx
    bonds_angles=[dihedral_cos(xyzcoords,idx),\
                  DM[i,j],angle_cos(xyzcoords,(i,j,k)), DM[j,k],angle_cos(xyzcoords,(j,k,l)), DM[k,l]] 
    # molgi=set(molg[i]).difference([j])
    # molgj=set(molg[j]).difference((i,k))
    # molgk=set(molg[k]).difference((j,l))
    # molgl=set(molg[l]).difference([k])

    # env_i=[]
    # if charges[i]!=0:
    #     for atom in molgi:
    #         env_i.append([charges[atom],DM[atom,i], angle_cos(xyzcoords,(atom,i,j)),\
    #         dihedral_cos(xyzcoords,(atom,i,j,k))])
    #     env_i=sort_trail_list(env_i,3*4)
    # env_j=[]
    # for atom in molgj:
    #     env_j.append([charges[atom],DM[atom,j], angle_cos(xyzcoords,(atom,j,k)),\
    #     dihedral_cos(xyzcoords,(atom,j,k,l))])
    # env_j=sort_trail_list(env_j,2*4)
    # env_k=[]
    # for atom in molgk:
    #     env_k.append([charges[atom],DM[atom,k], angle_cos(xyzcoords,(atom,k,j)),\
    #     dihedral_cos(xyzcoords,(atom,k,j,i))])
    # env_k=sort_trail_list(env_k,2*4)
    # env_l=[]
    # if charges[l]!=0:
    #     for atom in molgl:
    #         env_l.append([charges[atom],DM[atom,l], angle_cos(xyzcoords,(atom,l,k)),\
    #         dihedral_cos(xyzcoords,(atom,l,k,j))])
    #     env_l=sort_trail_list(env_l,3*4)
    return array([*bonds_angles])#,*env_i,*env_j,*env_k,*env_l])


def build_outofplane_repr(charges,xyzcoords,idx,molg,DM):
    i,j,k,l=idx
    value_charges=[dihedral_cos(xyzcoords,idx),charges[j],charges[k],charges[l]]
    bonds_angles=[DM[i,j],DM[i,k],DM[i,l],angle_cos(xyzcoords,(j,i,k)),angle_cos(xyzcoords,(j,i,l)),\
              angle_cos(xyzcoords,(k,i,l))]
    # molgj=set(molg[j]).difference([i])
    # molgk=set(molg[k]).difference([i])
    # molgl=set(molg[l]).difference([i])
    # env_j=[]
    # if charges[j]!=0:
    #     for atom in molgj:
    #         env_j.append([charges[atom],DM[atom,j], angle_cos(xyzcoords,(atom,j,i)),\
    #         dihedral_cos(xyzcoords,(atom,j,k,l))])
    #     env_j=sort_trail_list(env_j,3*4)
    # env_k=[]
    # if charges[k]!=0:
    #     for atom in molgk:
    #         env_k.append([charges[atom],DM[atom,k], angle_cos(xyzcoords,(atom,k,j)),\
    #         dihedral_cos(xyzcoords,(atom,k,j,l))])
    #     env_k=sort_trail_list(env_k,3*4)
    # env_l=[]
    # if charges[l]!=0:
    #     for atom in molgl:
    #         env_l.append([charges[atom],DM[atom,l], angle_cos(xyzcoords,(atom,l,k)),\
    #         dihedral_cos(xyzcoords,(atom,l,k,j))])
    #     env_l=sort_trail_list(env_l,3*4)
    return array([*value_charges,*bonds_angles])#,*env_j,*env_k,*env_l])
