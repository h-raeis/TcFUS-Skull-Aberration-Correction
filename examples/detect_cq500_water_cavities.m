function [waterMask, regions, info] = detect_cq500_water_cavities(HU, envelope, spacingMm, options)
% Conservative cavity candidates for a water-filled skull model.
% Thresholds are explicit research heuristics, not validated tissue labels.
% Do not threshold all low-density bone or fill holes across cortical septa.
arguments
    HU (:,:) double {mustBeFinite}
    envelope (:,:) logical
    spacingMm (1,2) double {mustBePositive}
    options.SeedHU (1,1) double {mustBeFinite} = -700
    options.GrowHU (1,1) double {mustBeFinite} = -300
    options.MinimumAreaMm2 (1,1) double {mustBePositive} = 2
    options.MinimumCoreAreaMm2 (1,1) double {mustBePositive} = 0.5
end
assert(isequal(size(HU), size(envelope)), 'HU/mask size mismatch.');
assert(options.SeedHU < options.GrowHU && options.GrowHU < 0, ...
    'Require SeedHU < GrowHU < 0.');
pixelArea = prod(spacingMm);
seed = envelope & HU <= options.SeedHU;
candidate = envelope & HU <= options.GrowHU;
components = bwconncomp(candidate, 8);
border = bwperim(envelope, 8);
waterMask = false(size(envelope));
regions = table('Size',[0 8], 'VariableTypes', ...
    {'double','double','double','double','double','logical','logical','string'}, ...
    'VariableNames', {'ComponentID','AreaMm2','CoreAreaMm2','MinimumHU', ...
    'MeanHU','TouchesEnvelopeBoundary','Accepted','Reason'});
for k = 1:components.NumObjects
    pixels = components.PixelIdxList{k};
    coreArea = nnz(seed(pixels)) * pixelArea;
    if coreArea == 0, continue; end
    area = numel(pixels) * pixelArea;
    touches = any(border(pixels));
    accepted = area >= options.MinimumAreaMm2 && ...
        coreArea >= options.MinimumCoreAreaMm2;
    reason = "Accepted air-core region (water-filled specimen, including open cavities)";
    if touches && ~accepted
        reason = "Review: air region touches envelope boundary";
    elseif area < options.MinimumAreaMm2 || coreArea < options.MinimumCoreAreaMm2
        reason = "Review: small air region; preserve possible low-density bone";
    end
    if accepted, waterMask(pixels) = true; end
    regions(end+1,:) = {k, area, coreArea, min(HU(pixels)), mean(HU(pixels)), ...
        touches, accepted, reason};
end
info.AcceptedCount = nnz(regions.Accepted);
info.UnclassifiedAirPixels = nnz(seed & ~waterMask);
end
