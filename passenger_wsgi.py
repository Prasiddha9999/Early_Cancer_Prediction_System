import sys
import os

# Limit TensorFlow and OpenBLAS threading (to avoid 503 errors on shared hosting)
os.environ["OMP_NUM_THREADS"] = "1"
os.environ["TF_NUM_INTRAOP_THREADS"] = "1"
os.environ["TF_NUM_INTEROP_THREADS"] = "1"
os.environ["CUDA_VISIBLE_DEVICES"] = "-1"

# Full path to your project
project_home = '/home3/regmipra/lungcancer.regmicode.com'
if project_home not in sys.path:
    sys.path.insert(0, project_home)

# Activate the virtual environment
activate_env = '/home/regmipra/virtualenv/lungcancer.regmicode.com/3.11/bin/activate_this.py'
with open(activate_env) as f:
    exec(f.read(), {'__file__': activate_env})

# Set the Django settings module
os.environ['DJANGO_SETTINGS_MODULE'] = 'lung_cancer_detection.settings'

# Get WSGI application
from django.core.wsgi import get_wsgi_application
application = get_wsgi_application()
