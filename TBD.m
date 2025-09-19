%______________________________________________________________________________________________%
%  Three-Body Deterministic Optimizer (TBD) source codes (version 1.0)                         %
%                                                                                              %
%  Developed in MATLAB R2024a                                                                  %
%  Author and programmer: Ali Rodan                                                            %
%                         e-Mail: alirodan@gmail.com                                           %
%                         Homepages:                                                           %
%                         1- https://scholar.google.co.uk/citations?user=n8Z3RMwAAAAJ&hl=en    %
%                         2- https://www.researchgate.net/profile/Ali-Rodan                    %
%                                                                                              %
%   Paper Title:Three-Body Deterministic Optimizer (TBD): A Novel Non-Random Nature-Inspired 
%               Metaheuristic for Engineering Design and Hyperparameter Optimization   %
%                   A. Rodan, Y. Sanjalawe, and Peter Tino (2025)                              %
%          Three-Body Deterministic Optimizer (TBD): A Novel Non-Random Nature-Inspired        %
%                                                                                              %
%______________________________________________________________________________________________%
% Three Body Deterministic optimizer (TBD) is a purely deterministic global optimizer 
% inspired by the classical three-body problem in orbital mechanics, using a logistic-map chaotic sequence.

%function [BestOrbitValue, BestOrbitVector, OrbitalTrajectory] = TBD( ...
    %NumBodies, MaxCycles, LowerBound, UpperBound, SpaceDim, CostFunction)

function [BestOrbitValue, BestOrbitVector, OrbitalTrajectory, FinalBodies] = TBD( ...
    NumBodies, MaxCycles, LowerBound, UpperBound, SpaceDim, CostFunction)


    %% 0) Ensure LowerBound, UpperBound match dimension
    LowerBound = LowerBound(:)'; 
    UpperBound = UpperBound(:)';
    if isscalar(LowerBound)
        LowerBound = repmat(LowerBound,1,SpaceDim);
    end
    if isscalar(UpperBound)
        UpperBound = repmat(UpperBound,1,SpaceDim);
    end
    if numel(LowerBound) ~= SpaceDim || numel(UpperBound) ~= SpaceDim
        error('LowerBound/UpperBound must match SpaceDim in length.');
    end

    %% 1) Setup local logistic chaos state
    ChaosState   = 0.2;  % seed in (0,1)
    ChaosControl = 4;    % logistic map parameter => fully chaotic

    % Nested function to update and return new chaotic value in (0,1).
    function cVal = updateChaoticOrbit()
        ChaosState = ChaosControl * ChaosState * (1 - ChaosState);
        cVal       = ChaosState;
    end

    % Nested function to get distinct indices using the same updateChaoticOrbit()
    function idxList = getDistinctBodies(iExclude, nBodies, k)
        % Quick check that nBodies is large enough
        if nBodies < k+1
            error('Number of bodies must be at least %d, but got %d.', k+1, nBodies);
        end

        idxList = zeros(1, k);
        for s = 1:k
            while true
                val = updateChaoticOrbit();  % call the logistic map
                pos = 1 + floor(val * nBodies);  % in [1..nBodies]
                if pos ~= iExclude && ~ismember(pos, idxList)
                    idxList(s) = pos;
                    break;
                end
            end
        end
    end

    %% 2) Initialize body positions using chaos
    BodiesMatrix = zeros(NumBodies, SpaceDim);
    for i = 1:NumBodies
        for d = 1:SpaceDim
            chaoticCoord = updateChaoticOrbit();
            BodiesMatrix(i,d) = LowerBound(d) + chaoticCoord*(UpperBound(d) - LowerBound(d));
        end
    end

    % Track best
    BestOrbitVector   = zeros(1, SpaceDim);
    BestOrbitValue    = inf;
    OrbitalTrajectory = zeros(1, MaxCycles);

    % Evaluate initial cost
    BodiesCost = inf(1, NumBodies);
    for i = 1:NumBodies
        BodiesCost(i) = CostFunction(BodiesMatrix(i, :));
        if BodiesCost(i) < BestOrbitValue
            BestOrbitVector = BodiesMatrix(i, :);
            BestOrbitValue  = BodiesCost(i);
        end
    end

    %% 3) Main orbital loop
    for cycle = 1 : MaxCycles
        % Gravitational factor
        GravFactor = (cycle / MaxCycles);

        % chaotic frequency
        freq = updateChaoticOrbit() * SpaceDim;

        for i = 1 : NumBodies
            OrbDiffA = (BestOrbitVector - BodiesMatrix(i, :));
            OrbDiffB = sin(freq * BodiesMatrix(i, :));

            %% (A) Newtonian Maneuver
            chaosVar1 = updateChaoticOrbit() * ones(1, SpaceDim);
            NewtonianPosition = OrbDiffA + chaosVar1 .* OrbDiffB;

            % Bounds check
            NewtonianPosition = max(NewtonianPosition, LowerBound);
            NewtonianPosition = min(NewtonianPosition, UpperBound);

            %% (B) Lagrangian Maneuver
            bodyList = getDistinctBodies(i, NumBodies, 2);
            BodyA    = BodiesMatrix(bodyList(1), :);
            BodyB    = BodiesMatrix(bodyList(2), :);
            BodyC    = BodyA - BodyB; 

            chaosVar2 = updateChaoticOrbit() * ones(1, SpaceDim);
            chaosVar3 = updateChaoticOrbit() * ones(1, SpaceDim);
            chaosVar4 = updateChaoticOrbit() * ones(1, SpaceDim);

            LagrangianPosition = BodiesMatrix(i,:) ...
               + (1 - chaosVar2) .* BodyC ...
               + GravFactor * (1 - chaosVar3) .* OrbDiffA ...
               + GravFactor * (1 - chaosVar4) .* OrbDiffB;

            % Bounds check
            LagrangianPosition = max(LagrangianPosition, LowerBound);
            LagrangianPosition = min(LagrangianPosition, UpperBound);

            %% (C) cost-function call for both maneuvers
            NewtonianCost   = CostFunction(NewtonianPosition);
            LagrangianCost  = CostFunction(LagrangianPosition);

            % Compare which is better
            if NewtonianCost < LagrangianCost
                CandidatePos  = NewtonianPosition;
                CandidateCost = NewtonianCost;
            else
                CandidatePos  = LagrangianPosition;
                CandidateCost = LagrangianCost;
            end

            %% (D) Update if better
            if CandidateCost < BodiesCost(i)
                BodiesMatrix(i, :) = CandidatePos;
                BodiesCost(i)      = CandidateCost;
                if CandidateCost < BestOrbitValue
                    BestOrbitVector = CandidatePos;
                    BestOrbitValue  = CandidateCost;
                end
            end
        end

        % Record best so far
        OrbitalTrajectory(cycle) = BestOrbitValue;
    end
FinalBodies = BodiesMatrix;
end
