import hw8,time
if __name__=='__main__':
 t=time.time();s=hw8.q2(6,900,workers=6,out='results/numerical_check')
 print('Six complete paired numerical checks:',6*180,'fits, seconds',time.time()-t)
