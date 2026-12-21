function skull_mask = prepare_mask(sample_id, dicom_file)
% Rebuild a held-out skull mask from a locally obtained CQ500 DICOM slice.
% The output is saved outside the tracked example data.
root = fileparts(fileparts(mfilename('fullpath')));
samples = readtable(fullfile(root,'metadata','temporal_samples.csv'),TextType='string');
row = samples(samples.sample_id == sample_id,:);
assert(height(row)==1,'Unknown held-out sample ID.');
info = dicominfo(dicom_file);
direction = double(info.ImageOrientationPatient(:));
normal = cross(direction(1:3),direction(4:6));
position = dot(normal/norm(normal),double(info.ImagePositionPatient(:)));
assert(abs(position-row.position_mm)<1e-4,'Slice position mismatch. Check the selected series.');
hu = int16(double(dicomread(info))*double(info.RescaleSlope)+double(info.RescaleIntercept));
spacing = double(info.PixelSpacing(:).');
assert(isequal(size(hu),[512 512]),'Unexpected DICOM dimensions.');
options = struct('MaximumGapMm',2,'MinimumCavityAreaMm2',1000, ...
    'MaximumCentralOffsetMm',40,'MinimumAngularCoverage',0.8, ...
    'MinimumMeanThicknessMm',1,'MaximumMeanThicknessMm',20);
head = buildHeadMask(reshape(hu,512,512),spacing,-200);
g = extractSliceGeometry(hu,head,spacing,300,options);
assert(g.Success,'Skull segmentation failed: %s',g.Message);
source = g.SkullMask;
hu(~source) = 0;
water = detect_cq500_water_cavities(double(hu),source,spacing);
axis_m = (-460:459)' * 0.00025;
shift = [0 0];
bone = resampleMask(source,spacing,shift,axis_m);
[i,j] = find(bone);
if max(hypot(axis_m(i),axis_m(j))) > 0.105 || any(bone([1 end],:),'all') || any(bone(:,[1 end]),'all')
    p = regionprops(bwareafilt(imfill(source,'holes'),1,8),'Centroid');
    shift = -(fliplr(p.Centroid)-[257 257]).*(spacing*1e-3);
    bone = resampleMask(source,spacing,shift,axis_m);
end
if any(water,'all')
    bone = bone & ~resampleMask(water,spacing,shift,axis_m);
end
skull_mask = logical(bone);
% Verify the mask in row-major byte order before saving it locally.
md = java.security.MessageDigest.getInstance('SHA-256');
md.update(int8(reshape(skull_mask.',[],1)));
checksum = lower(reshape(dec2hex(typecast(md.digest(),'uint8'),2).',1,[]));
assert(strcmp(checksum,row.mask_sha256),'Mask mismatch. Verify the subject, series and DICOM filename.');
folder = fullfile(root,'data','masks');
if ~isfolder(folder), mkdir(folder); end
save(fullfile(folder,sprintf('mask_%04d.mat',sample_id)),'skull_mask','-v7');
end

function mask = resampleMask(source,spacing,shift,axis_m)
x = (-256:255)*(spacing(1)*1e-3)+shift(1);
y = (-256:255)*(spacing(2)*1e-3)+shift(2);
distance = bwdist(~source)-bwdist(source);
F = griddedInterpolant({x,y},distance,'linear','none');
mask = F({axis_m,axis_m}) > 0;
end

function headMask = buildHeadMask(HUVolume, pixelSpacing, headThresholdHU)
volumeSize = [size(HUVolume,1), size(HUVolume,2), 1];
headMask = false(volumeSize);
minimumAreaPixels = max(25, round(500 / prod(pixelSpacing)));
openingRadius = max(1, round(0.75 / mean(pixelSpacing)));
openingElement = strel('disk', openingRadius, 0);
imageCentre = ([volumeSize(1), volumeSize(2)] + 1) / 2;
centralScale = 0.35 * min(volumeSize(1:2));

for sliceIndex = 1:volumeSize(3)
    candidate = HUVolume(:, :, sliceIndex) > headThresholdHU;
    candidate = imopen(candidate, openingElement);
    components = bwconncomp(candidate, 8);
    if components.NumObjects == 0
        continue;
    end

    bestScore = -Inf;
    bestPixels = [];
    for componentIndex = 1:components.NumObjects
        pixels = components.PixelIdxList{componentIndex};
        if numel(pixels) < minimumAreaPixels
            continue;
        end
        [rows, columns] = ind2sub(volumeSize(1:2), pixels);
        offset = norm([mean(rows), mean(columns)] - imageCentre);
        score = numel(pixels) * exp(-(offset / centralScale)^2);
        if score > bestScore
            bestScore = score;
            bestPixels = pixels;
        end
    end

    if isempty(bestPixels)
        continue;
    end
    selected = false(volumeSize(1:2));
    selected(bestPixels) = true;
    headMask(:, :, sliceIndex) = imfill(selected, 'holes');
end
end

function geometry = extractSliceGeometry(imageHU, headMask, pixelSpacing, threshold, options)
geometry = failedGeometry("NoClosedCentralCavity");
if ~any(headMask, 'all')
    geometry.Message = "NoHeadComponent";
    return;
end

gapRadiusPixels = max(1, round(options.MaximumGapMm / mean(pixelSpacing)));
gapElement = strel('disk', gapRadiusPixels, 0);
minimumBonePixels = max(5, round(5 / prod(pixelSpacing)));
boneSeed = imageHU >= threshold & headMask;
boneSeed = bwareaopen(boneSeed, minimumBonePixels, 8);
closedBone = imclose(boneSeed, gapElement);

allHoles = imfill(closedBone, 'holes') & ~closedBone;
holeComponents = bwconncomp(allHoles, 8);
if holeComponents.NumObjects == 0
    return;
end

headCentroid = binaryCentroid(headMask);
bestHoleScore = -Inf;
bestHolePixels = [];
minimumCavityPixels = options.MinimumCavityAreaMm2 / prod(pixelSpacing);
for componentIndex = 1:holeComponents.NumObjects
    pixels = holeComponents.PixelIdxList{componentIndex};
    if numel(pixels) < minimumCavityPixels
        continue;
    end
    [rows, columns] = ind2sub(size(imageHU), pixels);
    centroid = [mean(rows), mean(columns)];
    offsetMm = norm((centroid - headCentroid) .* pixelSpacing);
    if offsetMm > options.MaximumCentralOffsetMm
        continue;
    end
    score = numel(pixels) / (1 + (offsetMm / 20)^2);
    if score > bestHoleScore
        bestHoleScore = score;
        bestHolePixels = pixels;
    end
end
if isempty(bestHolePixels)
    geometry.Message = "NoLargeCentralCavity";
    return;
end

cavityCandidate = false(size(imageHU));
cavityCandidate(bestHolePixels) = true;
cavityCentroid = binaryCentroid(cavityCandidate);
labels = bwlabel(closedBone, 8);
adjacentLabels = unique(labels(imdilate(cavityCandidate, strel('disk', 1, 0))));
adjacentLabels(adjacentLabels == 0) = [];
if isempty(adjacentLabels)
    geometry.Message = "NoSkullComponentAroundCavity";
    return;
end

labelAreas = zeros(size(adjacentLabels));
for labelIndex = 1:numel(adjacentLabels)
    labelAreas(labelIndex) = nnz(labels == adjacentLabels(labelIndex));
end
[~, largestIndex] = max(labelAreas);
innerTableLabel = adjacentLabels(largestIndex);

% The inner and outer cortical tables can be disconnected at a conservative
% HU seed when the diploe is low density. Keep concentric, high-coverage
% components around the same cavity while rejecting small internal islands.
ringSeed = false(size(imageHU));
allLabels = unique(labels(:));
allLabels(allLabels == 0) = [];
minimumConcentricPixels = max(10, round(25 / prod(pixelSpacing)));
for labelIndex = 1:numel(allLabels)
    component = labels == allLabels(labelIndex);
    componentArea = nnz(component);
    if componentArea < minimumConcentricPixels
        continue;
    end
    componentCoverage = radialCoverage(component, cavityCentroid);
    componentCentroid = binaryCentroid(component);
    componentOffsetMm = norm((componentCentroid - cavityCentroid) .* pixelSpacing);
    if allLabels(labelIndex) == innerTableLabel || ...
            (componentCoverage >= 0.50 && componentOffsetMm <= 20)
        ringSeed = ringSeed | component;
    end
end
outerEnvelope = imfill(ringSeed, 'holes');
outerEnvelope = componentOverlapping(outerEnvelope, cavityCandidate);
if ~any(outerEnvelope, 'all')
    geometry.Message = "NoOuterSkullEnvelope";
    return;
end

innerCandidates = outerEnvelope & ~ringSeed;
innerCavity = componentOverlapping(innerCandidates, cavityCandidate);
if ~any(innerCavity, 'all')
    geometry.Message = "NoInnerCavity";
    return;
end

skullMask = outerEnvelope & ~innerCavity;
skullMask = imfill(skullMask, 'holes') & ~innerCavity;
if any(skullMask([1 end], :), 'all') || any(skullMask(:, [1 end]), 'all')
    geometry.Message = "SkullTouchesImageBorder";
    return;
end

cavityCentroid = binaryCentroid(innerCavity);
centralOffsetMm = norm((cavityCentroid - headCentroid) .* pixelSpacing);
cavityAreaMm2 = nnz(innerCavity) * prod(pixelSpacing);
maskAreaMm2 = nnz(skullMask) * prod(pixelSpacing);
outerPerimeterPixels = nnz(bwperim(outerEnvelope, 8));
meanThicknessMm = maskAreaMm2 / max(outerPerimeterPixels * mean(pixelSpacing), eps);
angularCoverage = radialCoverage(ringSeed, cavityCentroid);

if angularCoverage < options.MinimumAngularCoverage
    geometry.Message = "InsufficientAngularBoneCoverage";
    return;
end
if meanThicknessMm < options.MinimumMeanThicknessMm || ...
        meanThicknessMm > options.MaximumMeanThicknessMm
    geometry.Message = "ImplausibleMeanSkullThickness";
    return;
end
if centralOffsetMm > options.MaximumCentralOffsetMm
    geometry.Message = "CavityNotCentral";
    return;
end

geometry.Success = true;
geometry.Message = "AcceptedGeometry";
geometry.SkullMask = logical(skullMask);
geometry.InnerCavity = logical(innerCavity);
geometry.OuterEnvelope = logical(outerEnvelope);
geometry.CavityAreaMm2 = cavityAreaMm2;
geometry.MaskAreaMm2 = maskAreaMm2;
geometry.AngularCoverage = angularCoverage;
geometry.MeanThicknessMm = meanThicknessMm;
geometry.CentralOffsetMm = centralOffsetMm;
end

function geometry = failedGeometry(message)
geometry = struct('Success', false, 'Message', string(message), ...
    'SkullMask', false(0), 'InnerCavity', false(0), ...
    'OuterEnvelope', false(0), 'CavityAreaMm2', NaN, ...
    'MaskAreaMm2', NaN, 'OuterWidthMm', NaN, ...
    'AngularCoverage', NaN, 'MeanThicknessMm', NaN, ...
    'CentralOffsetMm', NaN);
end

function centroid = binaryCentroid(mask)
[rows, columns] = find(mask);
if isempty(rows)
    centroid = [NaN NaN];
else
    centroid = [mean(rows), mean(columns)];
end
end

function selected = componentOverlapping(mask, reference)
selected = false(size(mask));
components = bwconncomp(mask, 8);
if components.NumObjects == 0
    return;
end
bestOverlap = -1;
bestArea = -1;
bestPixels = [];
for componentIndex = 1:components.NumObjects
    pixels = components.PixelIdxList{componentIndex};
    overlap = nnz(reference(pixels));
    if overlap > bestOverlap || (overlap == bestOverlap && numel(pixels) > bestArea)
        bestOverlap = overlap;
        bestArea = numel(pixels);
        bestPixels = pixels;
    end
end
selected(bestPixels) = true;
end

function coverage = radialCoverage(mask, centroid)
[rows, columns] = find(mask);
if isempty(rows)
    coverage = 0;
    return;
end
angles = mod(atan2(rows - centroid(1), columns - centroid(2)), 2 * pi);
binCount = 180;
bins = min(binCount, floor(angles / (2 * pi) * binCount) + 1);
coverage = numel(unique(bins)) / binCount;
end

