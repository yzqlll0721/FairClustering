import gurobipy as gp
from gurobipy import GRB

m = gp.Model("test")
x = m.addVar(vtype=GRB.CONTINUOUS, name="x")
y = m.addVar(vtype=GRB.CONTINUOUS, name="y")
m.setObjective(x + y, GRB.MAXIMIZE)
m.addConstr(x + 2*y <= 4, "c0")
m.optimize()