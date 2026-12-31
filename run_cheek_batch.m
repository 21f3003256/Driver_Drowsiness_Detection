%% run_cheek_batch.m - cheek calculation on every image of a folder (press F5)
%  Same landmarks, forehead vessel and cheek code as run_drowsiness.m, without opening windows.
%  Writes into outFolder:
%    cheeks_summary.csv          one row per image (rule, temperatures, skin shares ...)
%    <same subfolders>\<name>_cheeks.png    the picture of window 3
%  Images already listed in cheeks_summary.csv are skipped, so an interrupted run
%  continues where it stopped. Delete outFolder to start again.
HERE = fileparts(mfilename('fullpath'));
addpath(HERE);

%% settings (if a variable already exists in the workspace, it is kept)
if ~exist('inFolder', 'var')
    inFolder = uigetdir(HERE, 'Folder with thermal images');
    if isequal(inFolder, 0), clear inFolder; return; end
end
if ~exist('outFolder', 'var'),  outFolder = fullfile(HERE, 'results', 'batch'); end
if ~exist('patterns', 'var'),   patterns = {'*.asc', '*.tif', '*.tiff', '*.png'}; end
if ~exist('keepIf', 'var'),     keepIf = @(file) true; end      % e.g. @(f) contains(f, '\images\')
cheekMaxDiff = 1;       % degC: medians further apart than this -> the higher cheek is taken
grayContrast = 5;
pythonExe = "C:\Users\Image Processing\AppData\Local\Python\pythoncore-3.14-64\python.exe";

%% run
dd_python_setup(pythonExe);
files = [];
for p = patterns, files = [files; dir(fullfile(inFolder, '**', p{1}))]; end %#ok<AGROW>
full = string(fullfile({files.folder}, {files.name}))';
full = sort(full(arrayfun(@(f) logical(keepIf(f)), full)));
if ~isfolder(outFolder), mkdir(outFolder); end
sumFile = fullfile(outFolder, 'cheeks_summary.csv');
done = strings(0);  rows = table();
if isfile(sumFile)
    rows = readtable(sumFile, 'TextType', 'string', 'Delimiter', ',');
    done = rows.file;
end
fprintf('%d images, %d already done\n', numel(full), nnz(ismember(extractAfter(full, strlength(inFolder) + 1), done)));

wasVisible = get(0, 'DefaultFigureVisible');
set(0, 'DefaultFigureVisible', 'off');
restore = onCleanup(@() set(0, 'DefaultFigureVisible', wasVisible));
w = warning('off', 'all');
nNew = 0;  failed = strings(0);  t0 = tic;
for i = 1:numel(full)
    rel = extractAfter(full(i), strlength(inFolder) + 1);
    if any(done == rel), continue; end
    try
        [sub, name] = fileparts(rel);  name = char(name);
        [T, info] = read_thermal(char(full(i)));
        isTemp = info.isRadiometric;
        M = [];  unit = 'gray';
        evalc('pts = dd_landmarks(T, [], 1.0, ''full'', true);');
        if isTemp            % gray pictures have no degC: the forehead value would mean nothing
            unit = [char(176) 'C'];
            evalc('M = dd_vessel(T, pts, name);');
        end
        evalc('[K, row] = dd_cheeks(T, pts, M, name, isTemp, cheekMaxDiff);');
        fig = dd_show_cheeks(T, K, pts, name, unit);
        outSub = fullfile(outFolder, sub);
        if ~isfolder(outSub), mkdir(outSub); end
        exportgraphics(fig, fullfile(outSub, [name '_cheeks.png']), 'Resolution', 80);
        close(fig);
        row = addvars(row, rel, 'Before', 1, 'NewVariableNames', 'file');
        if isempty(rows), rows = row; else, rows = [rows; row]; end %#ok<AGROW>
        nNew = nNew + 1;
        if mod(nNew, 100) == 0
            writetable(rows, sumFile);
            fprintf('  %d / %d  (%.0f s)\n', i, numel(full), toc(t0));
        end
    catch e
        close all
        failed(end+1) = rel + " : " + string(e.message); %#ok<SAGROW>
        fprintf('  FAILED %s\n', failed(end));
    end
end
warning(w);
if ~isempty(rows), writetable(rows, sumFile); end
fprintf('done: %d new, %d failed, %d rows in %s (%.0f s)\n', nNew, numel(failed), height(rows), sumFile, toc(t0));
if height(rows) > 0, disp(groupsummary(rows, 'rule')); end
