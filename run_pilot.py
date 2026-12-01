import hw8, time, json
if __name__ == '__main__':
    start=time.time()
    print(hw8.q1(1,out='results/pilot'))
    print(hw8.q2(2,30,2,out='results/pilot'))
    print('Pilot seconds:',time.time()-start)
