import os, sys
args = sys.argv[1:]
index = args.index('--alias')
alias = args[index:index + 2]
del args[index:index + 2]
os.execv(sys.executable, [sys.executable, '/home/samin/autonomy_stack_ros_humble/fast_downward/fast-downward.py'] + alias + args)
