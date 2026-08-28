import numpy as np
from Constants import Ha2KCal
def parse_xtb_g_ic(PICs,xyz, grad_file_path):
    if grad_file_path:
        g=parse_xtb_g(grad_file_path)
        g_ic = PICs.calcGrad(xyz, g.flatten())
    else:
        g_ic=None
    return g_ic
def parse_xtb_g(fn):
    gradient=[]
    with open(fn,'r') as f:
        lines=f.readlines()
        n_atm= (len(lines)-3)//2
        lines=lines[n_atm+2:-1]
        for l in lines:
            for f in l.split()[:]:
                gradient.append(float(f))
    gradient=np.array(gradient)
    return gradient

def parse_xtb_H(fn):
    hessian=[]
    with open(fn,'r') as f:
        lines=f.readlines()[1:]
        for l in lines:
            for f in l.split()[:]:
                hessian.append(float(f))
    hessian=np.array(hessian)
    hessian=hessian.reshape((int(len(hessian)**.5),int(len(hessian)**.5)))
    return hessian
    
def parse_xtb_log(logfile):
    """ units kCal/mol or kCal/mol/K
    """
    xtb_results={}
    with open(logfile,'r') as f:
        lines=f.readlines()
        keys_cal=['VIB','ROT','TR ','TOT ']
        temperature=298.15
        for line in lines:
            if 'VIB' in line:
                chunks=line.split()
                temperature=float(chunks[0])
                # xtb_results['H_vib']= float(chunks[3]) /1000
                # xtb_results['S_vib']= float(chunks[5])/1000
            if 'TOT ' in line:
                chunks=line.split()
                xtb_results['H_tot']= float(chunks[1])/1000
                xtb_results['S_tot']= float(chunks[3])/1000
            if 'zero point energy' in line:
                xtb_results['ZPE']= float(line.split()[4])*Ha2KCal
            if 'G(RRHO) contrib.' in line:
                xtb_results['G_tot']=float(line.split()[3])*Ha2KCal

        # xtb_results['G_vib']= xtb_results['H_vib']-xtb_results['S_vib']*temperature
    return xtb_results
