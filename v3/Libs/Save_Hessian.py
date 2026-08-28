from numpy import split,arange
def fmtsign(x):
    if x<0:return('-')
    else: return(' ')
def save_Hessian_txt(output,hp_CC):
    with open(output+'MLhessian','w') as fh: 
        output+'MLhessian'
        #write cartesian Hessian in a text file for xtb thermal analysis
        fh.writelines('$hessian \n')
        for row in hp_CC:
            rowprint=split(row,(1+arange(len(row)//5))*5)
            if len(rowprint[-1])==0:
                rowprint=rowprint[:-1]
            for r in rowprint:
                fh.writelines('     ')
                for x in r:
                    fh.writelines('  '+fmtsign(x)+f'{abs(x):10.10f}')
                fh.writelines('\n')
    return