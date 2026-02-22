"""
Multi-objective scrap minimization using NSGA-II.

Finds Pareto-optimal parameter settings balancing yield, energy, and throughput.
"""

from typing import Dict, List, Tuple
from dataclasses import dataclass
import numpy as np
from pymoo.algorithms.moo.nsga2 import NSGA2
from pymoo.core.problem import Problem
from pymoo.optimize import minimize
from pymoo.operators.crossover.sbx import SBX
from pymoo.operators.mutation.pm import PM
from pymoo.operators.sampling.rnd import FloatRandomSampling
from pymoo.termination import get_termination


@dataclass
class ParamRecommendation:
    """A recommended parameter setting with trade-off analysis."""
    parameter_values: Dict[str, float]
    yield_rate: float
    energy_per_part: float
    throughput_parts_per_hour: float
    feasibility_score: float  # 0-1, can we implement this?
    impact_score: float  # 0-1, how much improvement?
    reversibility_score: float  # 0-1, how easy to roll back?
    composite_rank_score: float
    reason: str


class ScrapMinimizationProblem(Problem):
    """Pymoo problem definition for scrap minimization."""
    
    def __init__(
        self,
        param_bounds: Dict[str, Tuple[float, float]],
        yield_model: callable,
        energy_model: callable,
        throughput_model: callable,
        constraints: Dict[str, callable] | None = None
    ):
        """
        Initialize optimization problem.
        
        Args:
            param_bounds: Dict of parameter names to (min, max) bounds
            yield_model: Function f(params) -> yield_rate [0,1]
            energy_model: Function f(params) -> energy_per_part [kWh]
            throughput_model: Function f(params) -> parts_per_hour
            constraints: Optional dict of constraint functions
        """
        self.param_names = list(param_bounds.keys())
        self.param_bounds = param_bounds
        self.yield_model = yield_model
        self.energy_model = energy_model
        self.throughput_model = throughput_model
        self.constraints_dict = constraints or {}
        
        # Extract bounds for pymoo
        lower_bounds = np.array([param_bounds[p][0] for p in self.param_names])
        upper_bounds = np.array([param_bounds[p][1] for p in self.param_names])
        
        super().__init__(
            n_var=len(self.param_names),
            n_obj=3,  # yield, energy, throughput
            n_ieq_constr=len(self.constraints_dict),
            bounds=(lower_bounds, upper_bounds)
        )
    
    def _evaluate(self, x, out, *args, **kwargs):
        """Evaluate objectives for population."""
        n_samples = x.shape[0]
        yields = np.zeros(n_samples)
        energies = np.zeros(n_samples)
        throughputs = np.zeros(n_samples)
        constraints_out = []
        
        for i in range(n_samples):
            param_dict = {
                name: x[i, j]
                for j, name in enumerate(self.param_names)
            }
            
            yields[i] = self.yield_model(param_dict)
            energies[i] = self.energy_model(param_dict)
            throughputs[i] = self.throughput_model(param_dict)
        
        # Objectives: maximize yield, minimize energy, maximize throughput
        out["F"] = np.column_stack([
            -yields,          # Negative for maximization
            energies,         # Minimize
            -throughputs      # Negative for maximization
        ])
        
        # Constraints (if any)
        if self.constraints_dict:
            constraint_vals = []
            for constraint_fn in self.constraints_dict.values():
                constraint_vals.append(constraint_fn(x))
            out["G"] = np.column_stack(constraint_vals)


class ScrapMinimizer:
    """Multi-objective optimization for scrap reduction."""
    
    def __init__(
        self,
        n_generations: int = 100,
        population_size: int = 50,
        feasibility_weight: float = 0.3,
        impact_weight: float = 0.5,
        reversibility_weight: float = 0.2
    ):
        """
        Initialize scrap minimizer.
        
        Args:
            n_generations: NSGA-II generations
            population_size: Population size
            feasibility_weight: Weight for feasibility in final scoring
            impact_weight: Weight for impact improvement
            reversibility_weight: Weight for reversibility
        """
        self.n_generations = n_generations
        self.population_size = population_size
        self.feasibility_weight = feasibility_weight
        self.impact_weight = impact_weight
        self.reversibility_weight = reversibility_weight
    
    def optimize(
        self,
        param_bounds: Dict[str, Tuple[float, float]],
        yield_model: callable,
        energy_model: callable,
        throughput_model: callable,
        baseline_params: Dict[str, float] | None = None,
        constraints: Dict[str, callable] | None = None,
        feasibility_fn: callable | None = None,
        reversibility_fn: callable | None = None
    ) -> List[ParamRecommendation]:
        """
        Optimize for Pareto-optimal parameter settings.
        
        Args:
            param_bounds: Parameter bounds
            yield_model: Yield prediction function
            energy_model: Energy consumption function
            throughput_model: Throughput function
            baseline_params: Current parameter values for delta analysis
            constraints: Optional constraint functions
            feasibility_fn: Function to score implementation feasibility
            reversibility_fn: Function to score rollback ease
        
        Returns:
            Sorted list of parameter recommendations
        """
        # Define and solve optimization problem
        problem = ScrapMinimizationProblem(
            param_bounds, yield_model, energy_model, throughput_model, constraints
        )
        
        algorithm = NSGA2(
            pop_size=self.population_size,
            sampling=FloatRandomSampling(),
            crossover=SBX(prob=0.9, eta=15),
            mutation=PM(eta=20),
            eliminate_duplicates=True
        )
        
        result = minimize(
            problem,
            algorithm,
            termination=get_termination("n_gen", self.n_generations),
            seed=42,
            verbose=False
        )
        
        # Convert solutions to recommendations
        recommendations = []
        baseline_yield = baseline_params and yield_model(baseline_params) or 0.9
        baseline_energy = baseline_params and energy_model(baseline_params) or 1.0
        
        for solution in result.X:
            param_dict = {
                name: solution[j]
                for j, name in enumerate(problem.param_names)
            }
            
            pred_yield = yield_model(param_dict)
            pred_energy = energy_model(param_dict)
            pred_throughput = throughput_model(param_dict)
            
            # Compute scores
            feasibility = feasibility_fn(param_dict) if feasibility_fn else 0.7
            impact = min(1.0, pred_yield / baseline_yield)
            reversibility = reversibility_fn(param_dict) if reversibility_fn else 0.8
            
            composite_rank = (
                self.feasibility_weight * feasibility +
                self.impact_weight * impact +
                self.reversibility_weight * reversibility
            )
            
            reason = (
                f"Yield: {pred_yield:.1%} "
                f"(baseline {baseline_yield:.1%}), "
                f"Energy: {pred_energy:.2f} kWh/part, "
                f"Throughput: {pred_throughput:.0f} pph"
            )
            
            recommendations.append(ParamRecommendation(
                parameter_values=param_dict,
                yield_rate=pred_yield,
                energy_per_part=pred_energy,
                throughput_parts_per_hour=pred_throughput,
                feasibility_score=feasibility,
                impact_score=impact,
                reversibility_score=reversibility,
                composite_rank_score=composite_rank,
                reason=reason
            ))
        
        # Sort by composite rank score
        return sorted(recommendations, key=lambda r: r.composite_rank_score, reverse=True)
