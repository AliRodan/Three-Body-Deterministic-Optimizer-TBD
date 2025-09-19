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
clear all 
clc

% Initialize parameters
NumBodies = 50;
MaxCycles = 1000; 
lb = -100;             
ub = 100;              
dim = 10;

% Define IEEE CEC2022 Function (F1-F12)
Fun = 1;

display(['Optimizing: ', num2str(Fun)]);

% Objective function for IEEE CEC2022 Function
fobj = @(x) cec22_test_func(x', Fun);


% Call the optimizer
[BestOrbitValue, BestOrbitVector, OrbitalTrajectory] = TBD(NumBodies, MaxCycles, lb, ub, ...
    dim, fobj);

display(['The best optimal value of the objective funciton found by TBD is : ', num2str(BestOrbitValue)]);