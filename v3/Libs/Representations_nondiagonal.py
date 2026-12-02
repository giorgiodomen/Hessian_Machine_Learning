from numpy import zeros,array,cos,sort,float16
from Repres_utils import angle_cos,dihedral_cos,sort_trail_list_of_lists


def reshape_atomic_env(env,length,reverse=True):
    """Reshapes an atomic environment (a list of lists containg distances, charges and angle widths),
         to a given length, and in a sorted ascending or descending order
    """
    env.sort(reverse=reverse)
    try:
        while len(env)!=length:
            if len(env)>length: env=env[:-1] # cuts if len is exceding the canonical shape
            elif len(env)<length: env.append([0,0,0,0])  # adds zero terms if len is shorter than canonical
    except:
        print(env)
        raise
    return env


def bond_edge_env(i,j,molg,charges,DM,xyzcoords):
    env_i=[]
    for k in set(molg[i]).difference([j]):
        molgk=set(molg[k]).difference([i])
        env_k=[charges[k],len(molgk),DM[k,i],angle_cos(xyzcoords,(j,i,k))]
        adj_k=[[charges[kn],DM[kn,k],angle_cos(xyzcoords,(i,k,kn)),dihedral_cos(xyzcoords,(j,i,k,kn))] for kn in molgk]
        adj_k=sort_trail_list_of_lists(adj_k,3*4)
        env_i.append(env_k+adj_k)
    return sort_trail_list_of_lists(env_i,3*(4+3*4))

def bond_bond_repr(charges,xyzcoords,idx,molg,DM):
    """Bond-bond adjacent, (i-j) (j-k)"""
    i,j,k=idx
    bonds_angles=[DM[i,j],DM[j,k],DM[i,k],angle_cos(xyzcoords,(i,j,k)),len(molg[j])-1]    #angle width 
    molgj=set(molg[j]).difference([i,k])
    env_j=[]
    for a1 in molgj:  
        env_j.append([charges[a1],DM[a1,j],angle_cos(xyzcoords,(k,j,a1)),dihedral_cos(xyzcoords,(i,j,k,a1))]) 
        molga1=set(molg[a1]).difference([j])
        env_a1=[]
        for atom in molga1:
            env_a1.append([charges[atom], DM[atom,a1],\
                        angle_cos(xyzcoords,(j,a1,atom)),dihedral_cos(xyzcoords,(i,j,a1,atom))])
        env_j[-1].extend(sort_trail_list_of_lists(env_a1,3*4) ) 
    env_j=sort_trail_list_of_lists(env_j,2*(4+3*4))
    env_i=[]
    if charges[i]!=0:
        env_i=bond_edge_env(i,j,molg,charges,DM,xyzcoords)
    env_k=[]
    if charges[k]!=1:
        env_k=bond_edge_env(k,j,molg,charges,DM,xyzcoords)
    return array([*bonds_angles,*env_i,*env_j,*env_k])


def angle_bond_incl_repr(charges,xyzcoords,idx,molg,DM):
    """ Angle-Bond sharing one side (i-j) <i-j-k>"""
    i,j,k=idx
    bonds_angles=[DM[i,j],DM[j,k],len(molg[i]),len(molg[k]),angle_cos(xyzcoords,(i,j,k))]
    molgi=set(molg[i]).difference([j])
    molgj=set(molg[j]).difference([i,k])
    molgk=set(molg[k]).difference([j])
    env_i,env_j,env_k=[],[],[]
    if charges[i]!=0:
        for atom in molgi:
            env_i.append([charges[atom],DM[atom,i],\
                angle_cos(xyzcoords,(atom,i,j)),dihedral_cos(xyzcoords,(atom,i,j,k))] )
        env_i=sort_trail_list_of_lists(env_i,3*4)
    for atom in molgj:
        env_j.append([charges[atom],DM[atom,j],\
            angle_cos(xyzcoords,(atom,j,i)),dihedral_cos(xyzcoords,(atom,j,i,k))] )
    env_j=sort_trail_list_of_lists(env_j,2*4)
    if charges[k]!=0:
        for atom in molgk:
            env_k.append([charges[atom],DM[atom,k],\
                angle_cos(xyzcoords,(atom,k,j)),dihedral_cos(xyzcoords,(atom,k,j,i))] )
        env_k=sort_trail_list_of_lists(env_k,3*4)    
    return  array([*bonds_angles,*env_i,*env_j,*env_k ])

def angle_bond_vertex_repr(charges,xyzcoords,idx,molg,DM):
    """ Bond-Angle sharing one vertex V <i-j-k> [j-b]"""
    i,j,k,b=idx
    molgi=set(molg[i]).difference([j])
    molgj=set(molg[j]).difference([i,k,b])
    molgk=set(molg[k]).difference([j])
    molgb=set(molg[b]).difference([j])
    bonds_angles=[DM[i,j],DM[j,k],DM[b,j],len(molgi),len(molgk),len(molgb), angle_cos(xyzcoords,(i,j,k)),\
             angle_cos(xyzcoords,(i,j,b)),angle_cos(xyzcoords,(k,j,b))]
    env_i,env_j,env_k,env_b=[],[],[],[]
    if len(molgj)==1: #not exec for planars
        j_n=molgj.pop()
        env_j.append([charges[j_n],len(molg[j_n]),DM[j_n,j],angle_cos(xyzcoords,(j_n,j,b)), \
            dihedral_cos(xyzcoords,(j_n,b,j,i))])
    env_j=sort_trail_list_of_lists(env_j,1*4) 
    if charges[b]!=1:
        for atom in molgb:
            env_b.append([charges[atom],DM[atom,b],\
                angle_cos(xyzcoords,(atom,b,j)), dihedral_cos(xyzcoords,(atom,b,j,i))] )
        env_b=sort_trail_list_of_lists(env_b,3*4)
    if charges[i]!=1:
        for atom in molgi:
            env_i.append([charges[atom],DM[atom,i],\
                angle_cos(xyzcoords,(atom,i,j)), dihedral_cos(xyzcoords,(atom,i,j,b))] )
        env_i=sort_trail_list_of_lists(env_i,3*4)
    if charges[k]!=1:
        for atom in molgk:
            env_k.append([charges[atom],DM[atom,k],\
                angle_cos(xyzcoords,(atom,k,j)), dihedral_cos(xyzcoords,(atom,k,j,b))] )
        env_k=sort_trail_list_of_lists(env_k,3*4)    
    return  array([*bonds_angles,*env_i,*env_j,*env_k,*env_b])




def angle_bond_contiguos_repr(charges,xyzcoords,idx,molg,DM):  
    """ Bond-Angle  <i-j-k> [k-b]"""
    i,j,k,b=idx
    molgi=set(molg[i]).difference([j])
    molgj=set(molg[j]).difference([i,k])
    molgk=set(molg[k]).difference([j,b])
    molgb=set(molg[b]).difference([k])
    bonds_angles=[DM[i,j],DM[j,k],DM[k,b],len(molgi),len(molgk),len(molgb), angle_cos(xyzcoords,(i,j,k)),\
             angle_cos(xyzcoords,(j,k,b))]
    env_i,env_j,env_k,env_b=[],[],[],[]
    if charges[b]!=1:
        for atom in molgb:
            env_b.append([charges[atom],DM[atom,b],\
                angle_cos(xyzcoords,(atom,b,k)), dihedral_cos(xyzcoords,(atom,b,k,j))] )
        env_b=sort_trail_list_of_lists(env_b,3*4)
    if charges[i]!=1:
        for atom in molgi:
            env_i.append([charges[atom],DM[atom,i],\
                angle_cos(xyzcoords,(atom,i,j)), dihedral_cos(xyzcoords,(atom,i,j,k))] )
        env_i=sort_trail_list_of_lists(env_i,3*4)    
    for atom in molgj:
        env_j.append([charges[atom],DM[atom,j],\
            angle_cos(xyzcoords,(atom,j,k)), dihedral_cos(xyzcoords,(atom,j,k,b))] )
    env_j=sort_trail_list_of_lists(env_j,2*4)   
    for atom in molgk:
        env_k.append([charges[atom],DM[atom,k],\
            angle_cos(xyzcoords,(atom,k,j)), dihedral_cos(xyzcoords,(atom,k,j,b))] )
    env_k=sort_trail_list_of_lists(env_k,2*4)    
    return  array([*bonds_angles,*env_i,*env_j,*env_k,*env_b])


def angle_angle_adj_repr(charges,xyzcoords,idx,molg,DM):
    # angles (i,j,k) (i,j,l) where side i-j is shared
    i,j,k,l=idx
    bonds_angles=[DM[i,j],DM[j,k],angle_cos(xyzcoords,(i,j,k)),\
         DM[i,l],DM[j,l],angle_cos(xyzcoords,(i,j,l)),\
        DM[k,l],DM[k,i],angle_cos(xyzcoords,(i,l,k))]
    molgi=set(molg[i]).difference([j])
    molgj=set(molg[j]).difference([k,i,l])
    molgk=set(molg[k]).difference([j])
    molgl=set(molg[l]).difference([j])
    env_i,env_j,env_k,env_l=[],[],[],[]
    if charges[i]!=1:
        for atom in molgi:
            env_i.append([charges[atom],DM[atom,i],angle_cos(xyzcoords,(atom,i,j)),\
                dihedral_cos(xyzcoords,(atom,i,j,k))] )
        env_i=sort_trail_list_of_lists(env_i,1*4)    
    for atom in molgj:
        env_j.append([charges[atom],DM[atom,j],angle_cos(xyzcoords,(atom,j,k)),\
                dihedral_cos(xyzcoords,(atom,j,k,l))] )
    env_j=sort_trail_list_of_lists(env_j,2*4)    

    for atom in molgk:
        env_k.append([charges[atom],DM[atom,k],\
            angle_cos(xyzcoords,(atom,k,j)), dihedral_cos(xyzcoords,(atom,k,j,i))] )
    env_k=sort_trail_list_of_lists(env_k,3*4)    
    if charges[l]!=1:
        for atom in molgl:
            env_l.append([charges[atom],DM[atom,l],\
                angle_cos(xyzcoords,(atom,l,j)), dihedral_cos(xyzcoords,(atom,l,j,i))] )
        env_l=sort_trail_list_of_lists(env_l,3*4)   
    return  array([*bonds_angles,*env_i,*env_j,*env_k,*env_l])



def angle_angle_consec_repr(charges,xyzcoords,idx,molg,DM):
    """ (i-j-k) and (j-k-l)"""
    i,j,k,l=idx
    bonds_angles=[dihedral_cos(xyzcoords,idx),DM[i,j],DM[j,k],angle_cos(xyzcoords,(i,j,k)),\
         DM[k,l],angle_cos(xyzcoords,(j,k,l)),DM[i,l]]
    molgi=set(molg[i]).difference([j])
    molgj=set(molg[j]).difference([k,i])
    molgk=set(molg[k]).difference([j,l])
    molgl=set(molg[l]).difference([k])
    env_i,env_j,env_k,env_l=[],[],[],[]
    if charges[i]!=1:
        for atom in molgi:
            env_i.append([charges[atom],DM[atom,i],angle_cos(xyzcoords,(atom,i,j)),\
                dihedral_cos(xyzcoords,(atom,i,j,k))] )
        env_i=sort_trail_list_of_lists(env_i,3*4)    
    for atom in molgj:
        env_j.append([charges[atom],DM[atom,j],angle_cos(xyzcoords,(atom,j,k)),\
                dihedral_cos(xyzcoords,(atom,j,k,l))])
    env_j=sort_trail_list_of_lists(env_j,2*4)      
    for atom in molgk:
        env_k.append([charges[atom],DM[atom,k],\
            angle_cos(xyzcoords,(atom,k,j)), dihedral_cos(xyzcoords,(atom,k,j,i))] )
    env_k=sort_trail_list_of_lists(env_k,2*4)    
    if charges[l]!=1:
        for atom in molgl:
            env_l.append([charges[atom],DM[atom,l],\
                angle_cos(xyzcoords,(atom,l,k)), dihedral_cos(xyzcoords,(atom,l,k,j))] )
        env_l=sort_trail_list_of_lists(env_l,3*4)   
    return array([*bonds_angles,*env_i,*env_j,*env_k,*env_l])

def planar_planar_side_vertex(charges,xyzcoords,idx,molg,DM):
    """ (i-j-k) and (l-k-m) charges j,k are in the IC label"""
    i,j,k,l,m=idx
    sort_list=[[ dihedral_cos(xyzcoords,(i,j,k,l)),charges[l],l],\
               [ dihedral_cos(xyzcoords,(i,j,k,m)),charges[m],m]]
    sort_list.sort()
    l,m=sort_list[0][2],sort_list[1][2]
    bonds_angles=[dihedral_cos(xyzcoords,(i,j,k,l)),DM[i,j],DM[j,k],DM[l,k],DM[k,l],\
                  angle_cos(xyzcoords,(i,j,k)),angle_cos(xyzcoords,(j,k,l)),\
                  angle_cos(xyzcoords,(l,k,m)), *sort_list[0][:2],*sort_list[1][:2]]
    return array([*bonds_angles])
   


def angle_angle_vert_repr(charges,xyzcoords,idx,molg,DM):
    """ i,j,k,l,v (i-v-j) (k-v-l) """
    i,j,k,l,v=idx
    bonds_angles=[DM[i,v],DM[j,v],angle_cos(xyzcoords,(i,v,j)),\
         DM[v,l],DM[v,k],angle_cos(xyzcoords,(k,v,l))]
    molgi=set(molg[i]).difference([v])
    molgj=set(molg[j]).difference([v])
    molgk=set(molg[k]).difference([v])
    molgl=set(molg[l]).difference([v])
    env_i,env_j,env_k,env_l=[],[],[],[]
    if charges[i]!=1:
        for atom in molgi:
            env_i.append([charges[atom],DM[atom,i],angle_cos(xyzcoords,(atom,i,v)),\
                dihedral_cos(xyzcoords,(atom,i,v,k))] )
        env_i=sort_trail_list_of_lists(env_i,3*4)    
    if charges[j]!=1:
        for atom in molgj:
            env_j.append([charges[atom],DM[atom,j],angle_cos(xyzcoords,(atom,j,v)),\
                dihedral_cos(xyzcoords,(atom,j,v,k))] )
        env_j=sort_trail_list_of_lists(env_j,3*4)    
    if charges[k]!=1:
        for atom in molgk:
            env_k.append([charges[atom],DM[atom,k],angle_cos(xyzcoords,(atom,k,v)),\
                dihedral_cos(xyzcoords,(atom,k,v,i))] )
        env_k=sort_trail_list_of_lists(env_k,3*4)      
    if charges[l]!=1:
        for atom in molgl:
            env_l.append([charges[atom],DM[atom,l],\
                angle_cos(xyzcoords,(atom,l,v)), dihedral_cos(xyzcoords,(atom,l,v,i))] )
        env_l=sort_trail_list_of_lists(env_l,3*4) 
    return array([*bonds_angles,*env_i,*env_j,*env_k,*env_l])




def dihedral_angle_ext(charges,xyzcoords,idx,molg,DM):
    """Representation for a pair of Dihedral(i-j-k-l) and Angle (k-l-m) coordinates """
    rv=[]
    i,j,k,l,m=idx
    for c in idx: rv.append(charges[c])  # charges
    rv.append(dihedral_cos(xyzcoords,(i,j,k,l)))  #dihedral width
    rv.extend([dihedral_cos(xyzcoords,(i,j,k,m)),angle_cos(xyzcoords,(k,l,m)),DM[l,m]]) # position of m
    rv.extend([DM[i,j],DM[j,k],DM[k,l]]) #Bond legths of dihedral's atoms
    rv.extend([angle_cos(xyzcoords,(i,j,k)),angle_cos(xyzcoords,(j,k,l))]) #Angle of dihedral's atoms
    env_l=[]
    for li in set(molg[l]).difference([m,k]):
        env_l.append([dihedral_cos(xyzcoords,(i,j,k,li)),charges[li],DM[l,li],angle_cos(xyzcoords,(k,l,li))])
    env_l= sort_trail_list_of_lists(env_l,2*4)
    env_k=[]
    for ki in set(molg[k]).difference([l,j]):
        env_k.append([dihedral_cos(xyzcoords,(i,j,k,ki)),charges[ki],DM[k,ki],angle_cos(xyzcoords,(j,k,ki))])
    env_k=sort_trail_list_of_lists(env_k,2*4)
    env_j=[]
    for ji in set(molg[j]).difference([i,k]):
        env_j.append([dihedral_cos(xyzcoords,(l,k,j,ji)),charges[ji],DM[j,ji],angle_cos(xyzcoords,(k,j,ji))])
    env_j=sort_trail_list_of_lists(env_j,2*4)
    env_i=[]
    for ii in set(molg[i]).difference([j]):
        env_i.append([dihedral_cos(xyzcoords,(j,k,i,ii)),charges[ii],DM[i,ii],angle_cos(xyzcoords,(j,i,ii))])
    env_i=sort_trail_list_of_lists(env_i,3*4)
    return array([*rv,*env_i,*env_j,*env_k,*env_l])


def dihedral_angle_int_l(charges,xyzcoords,idx,molg,DM):
    """Representation for a pair of Dihedral(i-j-k-l) and Angle (i-j-m) coordinates """
    rv=[]
    i,j,k,l,m=idx
    for c in idx: rv.append(charges[c])
    rv.append(dihedral_cos(xyzcoords,(i,j,k,l)))
    rv.extend([dihedral_cos(xyzcoords,(m,j,k,l)), angle_cos(xyzcoords,(i,j,m)),DM[j,m]])
    rv.extend([DM[i,j],DM[j,k],DM[k,l]]) #Bond legths of dihedral's atoms
    rv.extend([angle_cos(xyzcoords,(i,j,k)),angle_cos(xyzcoords,(j,k,l))]) #Angle of dihedral's atoms
    env_i=[]
    for ii in set(molg[i]).difference([j]):
        env_i.append([dihedral_cos(xyzcoords,(l,k,j,ii)),charges[ii],DM[i,ii],angle_cos(xyzcoords,(j,i,ii))])
    env_i=sort_trail_list_of_lists(env_i,3*4)
    env_j=[0]*4
    for ji in set(molg[j]).difference([i,k,m]):
        env_j=[dihedral_cos(xyzcoords,(l,k,j,ji)),charges[ji],DM[j,ji],angle_cos(xyzcoords,(k,j,ji))]

    env_k=[]
    for ki in set(molg[k]).difference([l,j]):
        env_k.append([dihedral_cos(xyzcoords,(i,j,k,ki)),charges[ki],DM[k,ki],angle_cos(xyzcoords,(j,k,ki))])
    env_k=sort_trail_list_of_lists(env_k,2*4)
    env_l=[]
    for li in set(molg[l]).difference([k]):
        env_l.append([dihedral_cos(xyzcoords,(i,j,k,li)),charges[li],DM[l,li],angle_cos(xyzcoords,(k,l,li))])
    env_l=sort_trail_list_of_lists(env_l,3*4)
    env_m=[]
    for mi in set(molg[m]).difference([j]):
        env_m.append([dihedral_cos(xyzcoords,(l,k,j,mi)),charges[mi],DM[m,mi],angle_cos(xyzcoords,(j,m,mi))])
    env_m=sort_trail_list_of_lists(env_m,3*4)
    return array([*rv,*env_i,*env_j,*env_k,*env_l,*env_m])




def dihedral_angle_int_c(charges,xyzcoords,idx,molg,DM):
    """Representation for a pair of Dihedral(i-j-k-l) and Angle (k-j-m) coordinates """
    rv=[]
    i,j,k,l,m=idx
    for c in idx: rv.append(charges[c])
    rv.append(dihedral_cos(xyzcoords,(i,j,k,l)))
    rv.extend([dihedral_cos(xyzcoords,(m,j,k,l)), angle_cos(xyzcoords,(k,j,m)),DM[j,m]])
    rv.extend([DM[i,j],DM[j,k],DM[k,l]]) #Bond legths of dihedral's atoms
    rv.extend([angle_cos(xyzcoords,(i,j,k)),angle_cos(xyzcoords,(j,k,l))]) #Angle of dihedral's atoms
    env_i=[]
    for ii in set(molg[i]).difference([j]):
        env_i.append([dihedral_cos(xyzcoords,(l,k,j,ii)),charges[ii],DM[i,ii],angle_cos(xyzcoords,(j,i,ii))])
    env_i=sort_trail_list_of_lists(env_i,3)
    env_j=[0]*4
    for ji in set(molg[j]).difference([i,k,m]):
        env_j=[dihedral_cos(xyzcoords,(l,k,j,ji)),charges[ji],DM[j,ji],angle_cos(xyzcoords,(k,j,ji))]
    env_k=[]
    for ki in set(molg[k]).difference([l,j]):
        env_k.append([dihedral_cos(xyzcoords,(i,j,k,ki)),charges[ki],DM[k,ki],angle_cos(xyzcoords,(j,k,ki))])
    env_k=sort_trail_list_of_lists(env_k,2*4)
    env_l=[]
    for li in set(molg[l]).difference([k]):
        env_l.append([dihedral_cos(xyzcoords,(i,j,k,li)),charges[li],DM[l,li],angle_cos(xyzcoords,(k,l,li))])
    env_l=sort_trail_list_of_lists(env_l,3*4)
    env_m=[]
    for mi in set(molg[m]).difference([j]):
        env_m.append([dihedral_cos(xyzcoords,(l,k,j,mi)),charges[mi],DM[m,mi],angle_cos(xyzcoords,(j,m,mi))])
    env_m=sort_trail_list_of_lists(env_m,3*4)
    return array([*rv,*env_i,*env_j,*env_k,*env_l,*env_m])




def oop_bond(charges,xyzcoords,idx,a,molg,DM):
    i,j,k,l=idx
    envi_list,enva_list=[],[]
    for atom in [j,k,l]:
        envi_list.append([charges[atom],DM[atom,i], angle_cos(xyzcoords,(a,i,atom))] )
    molga=set(molg[a]).difference([i])
    for atom in molga:
        enva_list.append([charges[atom],DM[atom,a], angle_cos(xyzcoords,(i,a,atom))] )
    while len(enva_list)<3:
        enva_list.append([0,0,0])
    enva_list=enva_list[:3]
    return array(envi_list+enva_list).flatten()
