# -*- coding: utf-8 -*-
"""
Created on Sat Sep 20 00:43:47 2025

@author: aliro
"""

# main.py
from get_f import Get_F
from TBD import TBD

def main():
    # Parameters
    NumBodies = 50
    f_name = 'F1'
    MaxCycles = 500

    # Get problem (LB, UB, Dim, Objective) from get_f.py
    LowerBound, UpperBound, SpaceDim, CostFunction = Get_F(f_name)

    # Run TBD (returns exactly three items)
    BestOrbitValue, BestOrbitVector, OrbitalTrajectory = TBD(
        NumBodies,
        MaxCycles,
        LowerBound,
        UpperBound,
        SpaceDim,
        CostFunction
    )

    # Report
    print(f"The best optimal value of the objective function found by TBD is : {BestOrbitValue}")

if __name__ == "__main__":
    main()
