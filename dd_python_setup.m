function dd_python_setup(PYEXE)
%DD_PYTHON_SETUP  Start Python and load the custom 54-landmark model (python\landmark_api.py).
%   dd_python_setup()           % uses the default python.exe below
%   dd_python_setup(PYEXE)
%   The model is loaded once per MATLAB session (first call takes a few seconds).
if nargin < 1 || isempty(PYEXE)
    PYEXE = "C:\Users\Image Processing\AppData\Local\Python\pythoncore-3.14-64\python.exe";
end
pyDir = char(fullfile(fileparts(mfilename('fullpath')), 'python'));
pe = pyenv;
if pe.Status == "NotLoaded"
    pyenv('Version', PYEXE, 'ExecutionMode', 'OutOfProcess');
end
if count(py.sys.path, pyDir) == 0
    insert(py.sys.path, int32(0), pyDir);
end
device = string(py.landmark_api.load());
fprintf('54-landmark model ready (%s)\n', device);
end
