from glob import glob
import sys

def ablate(filename):
    with open(filename, 'r') as f1:
        ablated = []
        ignoring = False
        for line in f1.readlines():
            if '### END SOLUTION' in line:
                ignoring = False
            if not ignoring:
                ablated.append(line
                        .replace('### END SOLUTION', '### END YOUR SOLUTION')
                        .replace('### BEGIN SOLUTION', '### BEGIN YOUR SOLUTION'))
            if '### BEGIN SOLUTION' in line:
                print('---> Removing solution in', filename)
                ignoring = True
                ablated.append(line.replace('### BEGIN SOLUTION', 'raise NotImplementedError()'))

    with open(filename, 'w') as f2:
        for line in ablated:
            f2.write(line)

def ablate2(filename):
    with open(filename, 'r') as f1:
        ablated = []
        ignoring = False
        for line in f1.readlines():
            if '/// END SOLUTION' in line or '/// END EXTRA SOLUTION CODE' in line:
                ignoring = False
            if not ignoring and '/// END EXTRA SOLUTION CODE' not in line and '/// BEGIN EXTRA SOLUTION CODE' not in line:
                ablated.append(line
                        .replace('/// END SOLUTION', '/// END YOUR SOLUTION')
                        .replace('/// BEGIN SOLUTION', '/// BEGIN YOUR SOLUTION'))
            if '/// BEGIN SOLUTION' in line:
                print('---> Removing solution in', filename)
                ignoring = True
                ablated.append(line.replace('/// BEGIN SOLUTION', ''))
            elif '/// BEGIN EXTRA SOLUTION CODE' in line:
                print('---> Removing solution in', filename)
                ignoring = True
                ablated.append(line.replace('/// BEGIN EXTRA SOLUTION CODE', ''))

    with open(filename, 'w') as f2:
        for line in ablated:
            f2.write(line)


if input("remove solution code from all python files in %s? (y/n) " % sys.argv[1]) == "y":
    for filename in glob('%s/**/*.py' % sys.argv[1], recursive=True):
        ablate(filename)
    for filename in ['%s/src/ndarray_backend_cpu.cc' % sys.argv[1], '%s/src/ndarray_backend_cuda.cu' % sys.argv[1]]:
        ablate2(filename)
