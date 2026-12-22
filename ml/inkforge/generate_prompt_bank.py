"""Targeted STEM Hard-Prompt Bank Generator using Meta Muse Ember 1.1 (Text Mode).

Generates tens of thousands of mathematically realistic, InkForge-composer-verified,
and InkTeX-v3-tokenizer-verified LaTeX prompts targeting known HMER & InkForge
failure modes (case/repeated-symbol confusion, digit<->letter, Latin<->Greek,
rare Greek & accents, named operators, brace/script scopes, 2D matrices, piecewise
cases, multi-line derivations, calculus, probability/stats, physics/engineering).

Output JSONL is drop-in compatible with `inkforge.composer.load_stratified_unimer_pools`,
`inkforge.generate_overnight`, and `inkforge.star_dpo`.
"""
from __future__ import annotations

import argparse
from collections import Counter
from concurrent.futures import ThreadPoolExecutor, as_completed
import json
import os
from pathlib import Path
import random
import re
import sys
import threading
import time
import urllib.error
import urllib.request
from typing import Any

ML_ROOT = Path(__file__).resolve().parents[1]
if str(ML_ROOT) not in sys.path:
    sys.path.insert(0, str(ML_ROOT))

from inkforge.composer import parse_unimer_prompt  # noqa: E402
from inkforge.tokenizer import (  # noqa: E402
    InkForgeTokenizer,
    detokenize_inkforge,
    tokenize_inkforge,
)
from tokenizer.latex_tokenizer import tokenize_latex  # noqa: E402
from v3.tokenizer_v3 import (  # noqa: E402
    MAX_BODY_TOKENS_V3,
    LatexTokenizerV3,
    safe_standardize_v3,
)

META_API_URL = "https://api.meta.ai/v1/chat/completions"
OPENROUTER_URL = "https://openrouter.ai/api/v1/chat/completions"

DEFAULT_INKFORGE_TOK = Path(r"E:\math-recogniser-training\inkforge_data_v3_spelled\tokenizer.json")
DEFAULT_V3_TOK = Path(r"E:\math-recogniser-training\v3-shards\tokenizer_v3.json")
DEFAULT_OUT_PATH = Path(r"E:\math-recogniser-training\inkforge_prompt_bank_v4\targeted_stem_prompts.jsonl")

# Weighted categories mapped to InkTeX v3 Phase-2 error forensics + InkForge weak spots + 2D layouts
CATEGORIES: list[dict[str, Any]] = [
    {
        "name": "case_and_repeated_sub",
        "weight": 1.15,
        "goal": (
            "Expressions intentionally mixing visually confusable uppercase/lowercase pairs "
            "(c/C, s/S, x/X, p/P, v/V, w/W, k/K, o/O, z/Z, u/U, y/Y) and repeated subscripted/superscripted "
            "symbols (e.g. c_1 C + c_2 C^2, P(X \\leq x) = p(x), S_k - s_k, V(v) = v^2 / V_0)."
        ),
        "subtopics": [
            "polynomials and power series with mixed c/C, k/K, x/X",
            "random variables X, Y, Z alongside realizations x, y, z and densities p, P",
            "kinematics and fluid velocity V, v, W, w, S, s",
            "sequences and partial sums S_n, s_n, C_k, c_k, P_k, p_k",
            "set/vector spaces U, u, V, v, W, w and linear maps",
            "thermodynamics and chemistry constants K, k, P, p, V, v, C, c",
            "signal/Fourier coefficients C_k, c_k, X_k, x_k, S_k, s_k",
            "recurrence relations and finite differences with z/Z, s/S, p/P",
            "functional equations mixing f, F, g, G, p, P, c, C",
            "inequalities and bounds with K, k, C, c, M, m, S, s",
        ],
        "palettes": [
            "c, C, x, X, k, K",
            "p, P, s, S, v, V",
            "w, W, z, Z, o, O",
            "u, U, y, Y, c, C",
            "k, K, p, P, x, X, z, Z",
        ],
    },
    {
        "name": "digit_letter_confusions",
        "weight": 1.15,
        "goal": (
            "Authentic STEM formulas dense with handwriting-confusable digit/letter pairs: "
            "1/l/I, 2/z/Z, 5/s/S, 0/O, 9/q/g, 6/b, 4/A, 7/T, 8/B, especially in coefficients, "
            "exponents, subscripts, and rational expressions."
        ),
        "subtopics": [
            "algebraic equations and rational functions using z, 2, s, 5, q, 9, b, 6",
            "complex variable z with powers z^2, 2z, 5s, s^5, 1/l, I_1",
            "number theory and modular/diophantine equations with 0, O, 1, l, 2, z, 9, q, g",
            "circuits and optics with I_1, l_1, R_0, O(n), 5s, 2z, 6b, 4A",
            "discrete math and asymptotic bounds O(n^2), O(2^z), l_1, I_0, q_9",
            "linear ODEs and Laplace transforms in s with 5s, s^2, 2z, 9q, 6b, 7T",
            "coordinate geometry and conics with 4A, 6b, 2z, 9g, l_1, 0, O",
            "polynomials and factorization mixing b/6, g/9, q/9, z/2, s/5, l/1",
            "combinatorial identities with I_1, l, 2, z, 5, s, 7, T, 8, B",
            "mechanics and ballistics with g, 9, t, 7, T, s, 5, v_0, O",
        ],
        "palettes": [
            "1, l, I, 2, z, Z",
            "5, s, S, 0, O, 9, q, g",
            "6, b, 4, A, 7, T, 8, B",
            "2, z, 5, s, 9, q, 1, l",
            "0, O, I, l, 6, b, 9, g, 2, z",
        ],
    },
    {
        "name": "latin_greek_confusions",
        "weight": 1.15,
        "goal": (
            "Authentic STEM formulas densely combining visually confusable Latin and Greek letters: "
            "v/\\nu, w/\\omega, p/\\rho, n/\\eta, x/\\chi, u/\\mu, k/\\kappa, r/\\gamma, a/\\alpha, "
            "B/\\beta, T/\\tau, E/\\epsilon/\\varepsilon, \\phi/\\varphi."
        ),
        "subtopics": [
            "fluid dynamics and continuum mechanics (\\rho, p, \\nu, v, \\mu, u, \\eta, n, \\tau, T)",
            "oscillations, waves, and acoustics (\\omega, w, \\nu, v, \\kappa, k, \\phi, \\varphi)",
            "electromagnetism and optics (\\varepsilon, E, \\mu, u, \\rho, p, \\chi, x, \\omega, w)",
            "statistical inference and hypothesis testing (\\chi, x, \\mu, u, \\alpha, a, \\beta, B, \\rho, p)",
            "relativity and particle physics (\\gamma, r, \\beta, B, v, \\nu, \\tau, T, E, \\epsilon)",
            "control theory and vibrations (\\zeta, \\omega, w, \\tau, T, \\eta, n, \\kappa, k)",
            "differential geometry and curvature (\\kappa, k, \\tau, T, \\gamma, r, \\alpha, a, \\phi, \\varphi)",
            "quantum mechanics and spectroscopy (\\nu, v, \\omega, w, \\chi, x, \\psi, \\varepsilon, E)",
            "thermodynamics and efficiency (\\eta, n, T, \\tau, p, \\rho, v, \\nu, \\gamma, r)",
            "optimization and convergence rates (\\alpha, a, \\beta, B, \\eta, n, \\mu, u, \\epsilon, E)",
        ],
        "palettes": [
            r"v, \nu, w, \omega, p, \rho",
            r"n, \eta, x, \chi, u, \mu",
            r"k, \kappa, r, \gamma, a, \alpha",
            r"B, \beta, T, \tau, E, \epsilon, \varepsilon",
            r"\phi, \varphi, \rho, p, \nu, v, \eta, n",
        ],
    },
    {
        "name": "rare_greek_and_accents",
        "weight": 1.0,
        "goal": (
            "Formulas rich in rarer Greek letters (\\xi, \\zeta, \\eta, \\kappa, \\tau, \\rho, \\chi, "
            "\\varphi, \\psi, \\Psi, \\Phi, \\Omega, \\Gamma, \\Lambda, \\Xi, \\Theta) and diacritic accents "
            "(\\hat, \\bar, \\tilde, \\vec, \\dot, \\ddot, \\overline, \\widehat, \\widetilde)."
        ),
        "subtopics": [
            "quantum wavefunctions \\Psi, \\Phi, \\varphi, \\psi, \\hat{H}, \\hat{p}, \\tilde{\\psi}",
            "special functions \\Gamma, \\zeta, \\Xi, \\Lambda, \\Omega, \\Theta, \\xi",
            "classical mechanics with \\dot{q}, \\ddot{q}, \\dot{\\theta}, \\ddot{x}, \\vec{r}, \\vec{v}, \\vec{F}",
            "statistics estimators \\hat{\\theta}, \\bar{x}, \\tilde{\\mu}, \\hat{\\sigma}, \\overline{X}, \\widehat{\\beta}",
            "complex analysis and conformal maps \\zeta, \\xi, \\eta, \\Omega, \\Gamma, \\overline{z}, \\widetilde{f}",
            "linear algebra and vector analysis \\vec{u}, \\vec{v}, \\hat{n}, \\hat{e}_i, \\bar{A}, \\tilde{x}",
            "asymptotics and PDEs \\xi, \\eta, \\tau, \\kappa, \\chi, \\Lambda, \\Phi, \\Psi",
            "solid state and dispersion relations \\omega(\\vec{k}), \\kappa, \\chi, \\Omega, \\Gamma, \\tau",
            "probability and Markov chains \\pi, \\Pi, \\Lambda, \\Gamma, \\xi_k, \\eta_k, \\bar{p}",
            "control and Kalman filtering \\hat{x}_k, \\tilde{y}_k, \\bar{P}, \\Phi_k, \\Gamma_k, \\Omega",
        ],
        "palettes": [
            r"\xi, \zeta, \eta, \kappa, \hat{x}, \bar{y}",
            r"\Psi, \Phi, \Omega, \Gamma, \Lambda, \tilde{\phi}",
            r"\dot{x}, \ddot{x}, \vec{v}, \hat{n}, \tau, \rho",
            r"\chi, \varphi, \psi, \Theta, \Xi, \overline{z}",
            r"\widehat{A}, \widetilde{B}, \bar{u}, \vec{F}, \zeta, \xi",
        ],
    },
    {
        "name": "named_operators_and_trig",
        "weight": 1.1,
        "goal": (
            "Formulas heavily exercising named LaTeX operators: \\ln, \\log, \\exp, \\sin, \\cos, \\tan, "
            "\\cot, \\sec, \\csc, \\arcsin, \\arccos, \\arctan, \\sinh, \\cosh, \\tanh, \\lim, \\Pr, "
            "\\det, \\max, \\min, \\gcd, \\dim, \\ker, \\deg, \\arg — mixing both parenthesized "
            "\\sin(x+y) and unparenthesized \\sin 2x or \\log_2 x forms."
        ),
        "subtopics": [
            "logarithmic and exponential identities (\\ln, \\log_b, \\exp)",
            "trigonometric identities and equations (\\sin, \\cos, \\tan, \\cot, \\sec, \\csc)",
            "inverse trig and hyperbolic functions (\\arcsin, \\arccos, \\arctan, \\sinh, \\cosh, \\tanh)",
            "limits and indeterminate forms (\\lim_{x \\rightarrow a}, \\lim_{n \\rightarrow \\infty})",
            "linear algebra operators (\\det, \\dim, \\ker, \\deg, \\arg)",
            "optimization and min-max objectives (\\max, \\min, \\arg\\min, \\arg\\max)",
            "number theory and polynomials (\\gcd, \\deg, \\log, \\exp)",
            "probability statements using \\Pr(...) with \\ln, \\exp, \\max, \\min",
            "calculus derivatives/integrals of trig, hyperbolic, and log functions",
            "complex numbers using \\arg(z), \\ln|z|, \\exp(i\\theta), \\cos\\theta + i\\sin\\theta",
        ],
        "palettes": [
            r"\ln, \log, \exp, \lim",
            r"\sin, \cos, \tan, \cot, \sec, \csc",
            r"\arcsin, \arccos, \arctan, \sinh, \cosh, \tanh",
            r"\det, \dim, \ker, \deg, \gcd, \arg",
            r"\Pr, \max, \min, \ln, \exp",
        ],
    },
    {
        "name": "brace_scope_and_nested_scripts",
        "weight": 1.05,
        "goal": (
            "Formulas testing exact 2D grouping and brace scopes: multi-token superscripts/subscripts "
            "(a^{b+c}, e^{-x^2/2}, x_{i,j}^{(k)}, 2^{n-1}+1), radicals with/without trailing terms "
            "(\\sqrt{a^2+b^2}+c, \\sqrt[n]{x^k+1}), nested fractions, and binomials \\binom{n}{k}."
        ),
        "subtopics": [
            "compound exponents vs baseline trailing terms (a^{n+1} - a^n, 2^{k-1} + 1)",
            "double scripts and tensor indices (T_{ij}^{kl}, x_{i,j}^{(m)}, a_{n+1}^2)",
            "radicals with nested expressions and nth roots (\\sqrt{x^2+y^2}+z, \\sqrt[3]{a+b})",
            "nested and continued fractions (\\frac{1}{1+\\frac{1}{x}}, \\frac{\\frac{a}{b}+c}{d})",
            "fractions with radicals and exponents in numerator/denominator",
            "binomial coefficients \\binom{n}{k} in sums, fractions, and recurrences",
            "Gaussian and exponential decay forms e^{-\\frac{(x-\\mu)^2}{2\\sigma^2}}",
            "power towers and iterated exponents (x^{y^z}, (a^b)^c = a^{bc})",
            "subscripted sums/integrals with compound bounds (\\sum_{k=0}^{n-1}, \\int_{-a}^{b+1})",
            "algebraic expressions with nested parentheses, brackets, and absolute values",
        ],
        "palettes": [
            r"\frac, \sqrt, ^{...}, _{...}",
            r"\binom, ^{n-k}, _{i,j}, \sqrt[n]",
            r"e^{-\frac{...}{...}}, x_{i+1}^{(k)}, \frac{...}{...}",
        ],
    },
    {
        "name": "calculus_sums_integrals",
        "weight": 0.95,
        "goal": (
            "Calculus, series, products, and vector calculus formulas using \\sum, \\prod, \\int, "
            "\\iint, \\oint, \\partial, \\nabla, \\infty, \\lim, Taylor/Fourier series, and ODEs/PDEs."
        ),
        "subtopics": [
            "definite and improper integrals with \\int_a^b, \\int_0^\\infty, \\int_{-\\infty}^\\infty",
            "infinite series and Taylor/Maclaurin expansions with \\sum_{n=0}^{\\infty}",
            "infinite and finite products with \\prod_{k=1}^n and \\prod_{p}",
            "partial derivatives and PDEs (heat, wave, Laplace, Burgers, KdV)",
            "vector calculus with \\nabla, \\oint, \\iint, divergence, curl, gradient",
            "Fourier and Laplace transforms with e^{-i\\omega t} and e^{-st}",
            "integration by parts, substitution, and reduction formulas",
            "ordinary differential equations (1st and 2nd order, Euler-Cauchy, Bessel, Legendre)",
            "multivariable chain rule and directional derivatives with \\partial",
            "limits of Riemann sums and asymptotic series",
        ],
        "palettes": [
            r"\sum, \int, \infty, \frac, \partial",
            r"\prod, \lim, \nabla, \oint, \iint",
            r"\int_0^\infty, \sum_{k=1}^n, \frac{\partial}{\partial x}",
        ],
    },
    {
        "name": "matrices_and_linear_algebra",
        "weight": 0.95,
        "goal": (
            "Pure 2x2 to 4x4 matrices (\\begin{bmatrix}...\\end{bmatrix}, \\begin{pmatrix}...\\end{pmatrix}, "
            "\\begin{vmatrix}...\\end{vmatrix}) AND single-line linear algebra equations with norms \\|x\\|_2, "
            "transposes A^T, inverses A^{-1}, eigenvalues, inner products, and determinants."
        ),
        "subtopics": [
            "2x2 and 3x3 bmatrix with symbolic/numeric/trig entries (pure matrix only, no prefix)",
            "2x2, 3x3, and 4x4 pmatrix rotation, permutation, and tridiagonal matrices (pure matrix only)",
            "2x2 and 3x3 vmatrix determinants with variables, Greek letters, and fractions (pure matrix only)",
            "2x3, 3x2, and 3x4 rectangular bmatrix/pmatrix (pure matrix only)",
            "column vectors (3x1 and 4x1) in pmatrix and bmatrix (pure matrix only)",
            "eigenvalue, characteristic polynomial, and trace/determinant equations",
            "norms, inner products, Cauchy-Schwarz, and least squares \\|Ax - b\\|_2^2",
            "matrix factorizations (LU, QR, SVD, Cholesky, diagonalization P\\Lambda P^{-1})",
            "Jacobian and Hessian 2x2/3x3 matrices with partial derivatives (pure matrix only)",
            "bilinear forms, Kronecker products \\otimes, and orthogonal projections",
        ],
        "palettes": [
            r"\begin{bmatrix}, \begin{pmatrix}, \begin{vmatrix}",
            r"\|x\|_2, A^T, A^{-1}, \det(A - \lambda I)",
            r"\frac{\partial f}{\partial x}, a_{ij}, \lambda_i, \otimes",
        ],
    },
    {
        "name": "piecewise_cases_and_logic",
        "weight": 0.9,
        "goal": (
            "Piecewise functions using \\begin{cases}...\\end{cases} (2-3 branches with & \\text{if } ... "
            "or & \\text{otherwise}) AND set theory / formal logic expressions using \\forall, \\exists, "
            "\\in, \\notin, \\subset, \\subseteq, \\cup, \\cap, \\setminus, \\Rightarrow, \\Leftrightarrow, "
            "\\neg, \\wedge, \\vee, \\mathbb{R}, \\mathbb{Z}, \\mathbb{N}, \\mathbb{C}."
        ),
        "subtopics": [
            "piecewise real functions f(x) = \\begin{cases} ... \\end{cases} (2-3 rows, clean short cells)",
            "indicator, ReLU, step, sign, and absolute value \\begin{cases} definitions",
            "piecewise probability PDFs and CDFs using \\begin{cases} and \\text{otherwise}",
            "recursive sequences a_n = \\begin{cases} ... \\end{cases} with base cases",
            "first-order logic quantifiers \\forall, \\exists, \\Rightarrow, \\Leftrightarrow, \\neg",
            "set algebra identities with \\cup, \\cap, \\setminus, \\subset, \\subseteq, \\emptyset",
            "epsilon-delta continuity and limit definitions with \\forall \\epsilon > 0, \\exists \\delta > 0",
            "number sets and mappings f: \\mathbb{R}^n \\rightarrow \\mathbb{R}, x \\in \\mathbb{Z}",
            "modular arithmetic and divisibility predicates with \\mid, \\equiv, \\forall",
            "Boolean algebra and De Morgan laws with \\wedge, \\vee, \\neg, \\Leftrightarrow",
        ],
        "palettes": [
            r"\begin{cases}, \text{if }, \text{otherwise}, \leq, \geq",
            r"\forall, \exists, \in, \notin, \Rightarrow, \Leftrightarrow",
            r"\cup, \cap, \setminus, \subseteq, \mathbb{R}, \mathbb{Z}",
        ],
    },
    {
        "name": "multiline_derivations",
        "weight": 0.75,
        "goal": (
            "Short 2-line or 3-line mathematical derivations separated strictly by \\\\ "
            "(no \\begin{aligned} wrapper and no & alignment tabs), such as step-by-step "
            "simplifications, chained equalities, or systems of 2-3 equations."
        ),
        "subtopics": [
            "2-line algebraic expansion and factoring derivations using \\\\",
            "3-line chained equality simplifications (expr_1 = expr_2 \\\\ = expr_3 \\\\ = expr_4)",
            "2-line systems of linear or nonlinear equations separated by \\\\",
            "2-line trig or log simplification steps separated by \\\\",
            "2-line derivative or integral evaluation steps separated by \\\\",
            "2-line inequality chains (a \\leq b \\\\ \\leq c) separated by \\\\",
            "3-line equation solving steps (e.g. 2x + 3 = 11 \\\\ 2x = 8 \\\\ x = 4)",
            "2-line physics substitution and final expression steps separated by \\\\",
        ],
        "palettes": [
            r"\\, =, +, -, \frac, \sqrt",
            r"\\, \leq, \geq, \Rightarrow, \sin, \cos, \ln",
        ],
    },
    {
        "name": "probability_stats_and_combinatorics",
        "weight": 0.9,
        "goal": (
            "Probability, statistics, information theory, and combinatorics formulas: conditional "
            "probabilities P(A|B), Bayes' rule, expectation E[X], variance, covariance, MLEs, "
            "distributions (Gaussian, Poisson, Binomial, Beta, Gamma, Chi-squared), entropy, KL divergence."
        ),
        "subtopics": [
            "conditional probability, law of total probability, and Bayes rule",
            "discrete distributions (Binomial, Poisson, Geometric, Hypergeometric) with \\binom and \\Pr",
            "continuous PDFs and CDFs (Normal, Exponential, Gamma, Beta, Cauchy, Student-t)",
            "expectation, variance, covariance, correlation, and Chebyshev/Markov inequalities",
            "sample statistics, confidence intervals, z-scores, t-statistics, and chi-squared tests",
            "maximum likelihood estimation and log-likelihoods with \\hat{\\theta}, \\ln, \\sum",
            "information theory: Shannon entropy, cross-entropy, mutual information, KL divergence",
            "combinatorics: permutations, binomial identities, inclusion-exclusion, generating functions",
            "Markov chains, transition probabilities, stationary distributions, and Chapman-Kolmogorov",
            "regression and Bayesian posteriors with \\hat{y}, \\bar{x}, \\beta_0, \\varepsilon_i",
        ],
        "palettes": [
            r"\Pr, P(A|B), \binom{n}{k}, \sum, \bar{x}, \hat{\theta}",
            r"\mu, \sigma^2, \chi^2, \lambda, \theta, \ln, \exp",
        ],
    },
    {
        "name": "physics_chemistry_and_engineering",
        "weight": 0.9,
        "goal": (
            "Real physics, physical chemistry, signal processing, and engineering equations: "
            "electromagnetism, quantum mechanics, mechanics, thermodynamics, relativity, circuits, "
            "control theory, optics, and machine learning loss functions."
        ),
        "subtopics": [
            "classical mechanics, Lagrangians, Hamiltonians, and orbital dynamics",
            "electromagnetism, Maxwell equations, Lorentz force, and RLC circuits",
            "quantum mechanics, Schrodinger equation, commutators, and uncertainty principle",
            "thermodynamics, statistical mechanics, partition functions, and ideal/van der Waals gases",
            "special and general relativity (Lorentz factor, metrics, four-momentum)",
            "optics, interference, diffraction, Snell's law, and thin lens equations",
            "signal processing, discrete Fourier/Z-transform, transfer functions H(s), H(z)",
            "fluid mechanics, Reynolds number, Bernoulli, and Navier-Stokes terms",
            "chemical kinetics, Nernst, Arrhenius, and equilibrium constants K_c, \\Delta G",
            "machine learning, softmax, attention, gradient descent, and regularization objectives",
        ],
        "palettes": [
            r"\hbar, \Psi, \nabla, \partial, \vec{E}, \vec{B}",
            r"\Delta, \Omega, \omega, \lambda, \theta, \dot{q}, \ddot{x}",
            r"\mathcal{L}, \mathcal{H}, \sum, \int, \exp, \ln",
        ],
    },
]

EXPANSION_CATEGORIES: list[dict[str, Any]] = [
    {
        "name": "geometry_proofs_and_arrows",
        "weight": 1.0,
        "goal": (
            "Euclidean/analytic geometry, logic proofs, and mappings heavily using under-covered symbols: "
            "\\angle, \\triangle, \\square, \\cong, \\simeq, \\parallel, \\perp, \\therefore, \\because, "
            "\\vdash, \\models, \\leftarrow, \\leftrightarrow, \\Leftarrow, \\Longrightarrow, "
            "\\Longleftrightarrow, \\mapsto, \\uparrow, \\downarrow."
        ),
        "subtopics": [
            "triangle congruence and similarity statements (\\triangle ABC \\cong \\triangle DEF, \\simeq, \\angle)",
            "parallel and perpendicular line proofs with \\parallel, \\perp, \\angle, \\therefore, \\because",
            "circle, polygon, and quadrilateral geometry with \\angle, \\triangle, \\square, \\perp",
            "formal logic entailment and sequents using \\vdash, \\models, \\therefore, \\because, \\neg",
            "bijections, group/ring homomorphisms, and maps using \\mapsto, \\leftarrow, \\leftrightarrow",
            "implication chains and equivalence proofs using \\Leftarrow, \\Longrightarrow, \\Longleftrightarrow",
            "monotone convergence and limit arrows using \\uparrow, \\downarrow, \\rightarrow, \\leftrightarrow",
            "analytic geometry slopes, distances, and perpendicularity with \\perp, \\parallel, \\angle, \\triangle",
        ],
        "palettes": [
            r"\angle, \triangle, \cong, \simeq, \parallel, \perp",
            r"\therefore, \because, \vdash, \models, \square",
            r"\leftarrow, \leftrightarrow, \Leftarrow, \Longrightarrow, \Longleftrightarrow",
            r"\mapsto, \uparrow, \downarrow, \triangle, \angle, \perp",
        ],
    },
    {
        "name": "orders_algebra_and_bigops",
        "weight": 1.0,
        "goal": (
            "Abstract algebra, order theory, discrete math, and arithmetic heavily exercising: "
            "\\div, \\mp, \\ast, \\star, \\bullet, \\oplus, \\odot, \\equiv, \\ll, \\gg, "
            "\\prec, \\succ, \\preceq, \\succeq, \\doteq, \\ni, \\supset, \\supseteq, \\varnothing, "
            "\\nexists, \\nmid, \\coprod, \\bigcup, \\bigcap, \\bigoplus, \\bigotimes, "
            "\\lceil, \\rceil, \\lfloor, \\rfloor."
        ),
        "subtopics": [
            "indexed set unions, intersections, and disjoint unions (\\bigcup, \\bigcap, \\coprod, \\varnothing, \\supset, \\supseteq, \\ni)",
            "direct sums and tensor products of modules/spaces (\\bigoplus, \\bigotimes, \\oplus, \\otimes, \\odot)",
            "floor and ceiling identities and bounds (\\lfloor x \\rfloor, \\lceil x \\rceil, \\div, \\equiv, \\nmid)",
            "partial orders, preference relations, and asymptotic dominance (\\prec, \\succ, \\preceq, \\succeq, \\ll, \\gg, \\doteq)",
            "binary algebraic operations, convolutions, and dual signs (\\ast, \\star, \\bullet, \\mp, \\oplus, \\odot)",
            "divisibility, non-divisibility, and congruence relations (a \\nmid b, a \\equiv b, \\nexists, \\varnothing)",
            "elementary and algebraic division equations using \\div, \\mp, \\lfloor, \\rfloor, \\lceil, \\rceil",
            "set containment and non-existence proofs using \\supset, \\supseteq, \\ni, \\varnothing, \\nexists",
        ],
        "palettes": [
            r"\bigcup, \bigcap, \coprod, \varnothing, \supset, \supseteq, \ni",
            r"\bigoplus, \bigotimes, \oplus, \odot, \ast, \star, \bullet",
            r"\lfloor, \rfloor, \lceil, \rceil, \div, \mp, \equiv, \nmid",
            r"\prec, \succ, \preceq, \succeq, \ll, \gg, \doteq, \nexists",
        ],
    },
    {
        "name": "rare_variants_boxed_and_ellipsis",
        "weight": 1.0,
        "goal": (
            "Equations heavily featuring variant Greek (\\vartheta, \\iota, \\varpi, \\varrho, "
            "\\varsigma, \\upsilon, \\Upsilon), special math symbols (\\aleph, \\ell, \\hbar, \\Im, \\Re), "
            "\\boxed{...} final answers, \\underline{...} vectors/terms, and 3x3/4x4 matrices with "
            "\\vdots, \\ddots, \\cdots, \\ldots."
        ),
        "subtopics": [
            "physics and geometry equations using \\vartheta, \\varrho, \\varpi, \\varsigma, \\upsilon, \\Upsilon, \\iota",
            "cardinals, complex parts, and norms using \\aleph_0, \\aleph_1, \\ell, \\hbar, \\Im(z), \\Re(z)",
            "boxed final answers and highlighted solutions using \\boxed{...} (algebra, calculus, trig, roots)",
            "underlined vectors, matrices, and terms using \\underline{u}, \\underline{v}, \\underline{A} with \\Re, \\Im",
            "3x3 and 4x4 pure symbolic matrices with \\vdots, \\ddots, \\cdots (pure matrix only, no prefix)",
            "general n-term sums, products, and sequences using \\cdots, \\ldots, \\ell, \\iota, \\upsilon",
            "quantum and complex analysis formulas mixing \\hbar, \\ell, \\Re, \\Im, \\vartheta, \\varrho, \\boxed{...}",
            "set theory and cardinality equations with \\aleph_0, \\aleph, \\varnothing, \\supset, \\underline{S}",
        ],
        "palettes": [
            r"\vartheta, \iota, \varpi, \varrho, \varsigma, \upsilon, \Upsilon",
            r"\aleph, \ell, \hbar, \Im, \Re, \boxed{...}",
            r"\underline{x}, \underline{v}, \boxed{...}, \cdots, \ldots",
            r"\begin{bmatrix}, \begin{pmatrix}, \vdots, \ddots, \cdots",
        ],
    },
    {
        "name": "compact_short_drills",
        "weight": 1.15,
        "min_tokens": 4,
        "max_tokens": 16,
        "length_profile": "VERY SHORT and crisp (4 to 14 tokens ONLY, compact single term/fraction/relation)",
        "goal": (
            "Short, crisp 4-to-14-token handwritten math expressions (compact fractions, radicals, "
            "short confusable pairs, trig/log terms, short inequalities, boxed answers, rare symbols, "
            "and compact matrix/cases cell expressions)."
        ),
        "subtopics": [
            "compact algebraic terms with digit/letter confusions (2z^2 - 5s, 9q + 6b, 1/l + I_0)",
            "compact Latin/Greek pairs (v/\\nu, w = \\omega t, p = \\rho g h, n \\eta, x \\chi, u \\mu)",
            "short fractions and radicals (\\frac{a}{b+1}, \\sqrt{x^2+1}, \\sqrt[3]{2z}, \\frac{1}{\\pi})",
            "short trig, log, and exp terms (\\ln(2x), \\sin 3\\theta, e^{-t/\\tau}, \\cos^2\\phi, \\tan\\alpha)",
            "short geometry, order, and arrow statements (\\angle ABC = 60, a \\parallel b, x \\mapsto x^2, a \\div b)",
            "short boxed answers and floor/ceilings (\\boxed{x=4}, \\lfloor 2x \\rfloor, \\lceil n/2 \\rceil, \\underline{v})",
            "short sums, integrals, and limits (\\int_0^1 x^2 dx, \\sum_{i=1}^n a_i, \\lim_{x \\rightarrow 0} f(x))",
            "short case-pair expressions (c_1 C, P(X=x), S_k - s_k, V/v_0, K_p = k)",
        ],
        "palettes": [
            r"2, z, 5, s, 9, q, 6, b, 1, l, I",
            r"v, \nu, w, \omega, p, \rho, \eta, n, \chi, x",
            r"\div, \mp, \equiv, \cong, \angle, \triangle, \mapsto",
            r"\boxed{...}, \underline{...}, \lfloor, \rfloor, \lceil, \rceil, \vartheta, \ell",
        ],
    },
    {
        "name": "long_complex_expressions",
        "weight": 0.9,
        "min_tokens": 48,
        "max_tokens": 115,
        "length_profile": "LONG and rich (55 to 95 tokens, single-line multi-term formula with nested fractions/scripts/sums/integrals)",
        "goal": (
            "Long, mathematically realistic 55-to-95-token single-line STEM equations: multi-term "
            "Taylor/Fourier expansions, PDEs, Lagrangians, Green/Stokes identities, probability bounds, "
            "nested fractions, and compound-script formulas to strengthen long-sequence HMER."
        ),
        "subtopics": [
            "long multi-term Taylor, Laurent, and Fourier series expansions with sums and factorials",
            "long fluid dynamics, Navier-Stokes, Maxwell, and Lagrangian/Hamiltonian PDEs",
            "long probability, Bayesian posterior, KL divergence, and statistical estimator equations",
            "long algebraic and trigonometric identities with nested fractions and radicals",
            "long calculus integration-by-parts, Green/Stokes/divergence, and chain-rule equations",
            "long quantum mechanics, perturbation theory, and relativity multi-term equations",
        ],
        "palettes": [
            r"\sum, \int, \frac, \sqrt, \partial, \nabla, \infty",
            r"\alpha, \beta, \gamma, \theta, \lambda, \mu, \sigma, \omega, \varphi, \Psi",
            r"\ln, \exp, \sin, \cos, \binom, \hat, \bar, \tilde, \vec",
        ],
    },
    {
        "name": "everyday_school_and_homework_math",
        "weight": 0.6,
        "goal": (
            "Everyday high-school and first-year college handwritten math: arithmetic with \\div and \\times, "
            "decimals, percentages \\%, linear/quadratic factoring, rationalizing denominators, "
            "interval/compound inequalities, area/volume/Pythagoras, and boxed answers \\boxed{...}."
        ),
        "subtopics": [
            "arithmetic, order of operations, fractions, and percentages using \\div, \\times, \\%",
            "quadratic formula, completing the square, and polynomial factoring with \\pm, \\mp, \\sqrt",
            "compound inequalities and absolute value equations (-3 < 2x - 1 \\leq 7, |3x - 5| \\geq 4)",
            "geometry perimeter, area, volume, slope, midpoint, and distance formulas with \\pi, \\angle, \\triangle",
            "2-step homework solutions separated by \\\\ ending with a clean result or \\boxed{...}",
            "exponent rules, scientific notation (3.2 \\times 10^{-4}), and radical simplification",
        ],
        "palettes": [
            r"\div, \times, \%, \pm, \mp, \sqrt, \frac",
            r"\leq, \geq, \neq, \angle, \triangle, \pi, \boxed{...}",
        ],
    },
]

PRESETS: dict[str, list[dict[str, Any]]] = {
    "core": CATEGORIES,
    "expansion": EXPANSION_CATEGORIES,
}

_FORBIDDEN_SNIPPETS = (
    r"\begin{aligned}",
    r"\begin{align",
    r"\begin{equation",
    r"\begin{gather",
    r"\begin{array}",
    r"\begin{split}",
    r"\displaystyle",
    r"\textstyle",
    r"\tag",
    r"\label",
    r"\color",
    r"\textbf",
    r"\textit",
    r"\emph",
    r"\hspace",
    r"\vspace",
    r"\phantom",
    r"\substack",
    r"\stackrel",
    r"\xrightarrow",
    r"\overbrace",
    r"\underbrace",
    r"\cancel",
    r"\boldsymbol",
    r"\bm",
    "$$",
)
# Whole commands only: `\bm` must not catch `\bmod`. Entries that end in a non-letter or are deliberate prefixes stay substrings.
_FORBIDDEN_RE = re.compile("|".join(
    re.escape(s) + (r"(?![A-Za-z])" if re.fullmatch(r"\\[A-Za-z]+", s) else "") for s in (*_FORBIDDEN_SNIPPETS, r"\colorbox", r"\cancelto")
))
# Sizing only, so `\left( x \right)` becomes `( x )`; the dot of `\left.` / `\right.` is an invisible delimiter, not a symbol
_LEFT_RIGHT_RE = re.compile(r"\\(?:left|right)(?![A-Za-z])(?:\s*\.)?")

# List markers: `1. x`, `2) y`, `* a`, `• a`. Never a sign (`-x`, `- x + 1`) or a decimal (`0.5 x`, `3.14 r^2`, `0.\overline{3}`)
_LEAD_NUM_RE = re.compile(r"^\s*(?:[1-9]\d{0,2}(?:\.\s+|\)\s*)|\*\s+|•\s*)")
_MULTI_SPACE_RE = re.compile(r"\s+")
_BAD_PROSE_RE = re.compile(r"(?<!\\)\b[a-z]{6,}\b")
_ALLOWED_PLAIN_WORDS = frozenset({
    "otherwise", "where", "bmatrix", "pmatrix", "vmatrix", "matrix", "cases",
    "arcsin", "arccos", "arctan", "limits", "forall", "exists", "subset",
    "subseteq", "supset", "supseteq", "setminus", "approx", "propto",
    "rightarrow", "leftarrow", "leftrightarrow", "Rightarrow", "Leftarrow",
    "Leftrightarrow", "mapsto", "uparrow", "downarrow", "parallel", "therefore",
    "because", "partial", "emptyset", "overline", "underline", "widehat",
    "widetilde", "mathbb", "mathcal", "mathbf", "mathrm", "varphi", "varepsilon",
    "vartheta", "upsilon", "lambda", "otimes", "oplus", "bullet", "cdot",
    "ldots", "cdots", "vdots", "ddots", "infty", "nabla", "angle", "times",
    "equiv", "simeq", "wedge", "boxed", "binom", "prime", "begin", "end",
})


def _balanced_braces(s: str) -> bool:
    depth = 0
    i = 0
    n = len(s)
    while i < n:
        ch = s[i]
        if ch == "\\" and i + 1 < n:
            i += 2
            continue
        if ch == "{":
            depth += 1
        elif ch == "}":
            depth -= 1
            if depth < 0:
                return False
        i += 1
    return depth == 0


def _strip_text_blocks(s: str) -> str:
    return re.sub(r"\\text\s*\{[^{}]*\}", "", s)


def _undouble_backslashes(s: str) -> str:
    """Undo accidental JSON-style escaping (`\\\\frac{a}{b}`) without eating row breaks (`a \\\\ \\sin x`, `a \\\\\\sin x`, `a \\\\ b`)."""
    runs = {len(m.group(0)) for m in re.finditer(r"\\+", s)}
    if runs and max(runs) >= 4 and all(n % 2 == 0 for n in runs):
        return re.sub(r"\\\\", lambda _m: "\\", s)  # the whole line is escaped, its row breaks (`\\\\`) too
    if runs and all(n % 2 == 0 for n in runs) and re.search(r"(?<!\\)\\\\[A-Za-z]{2,}", s):
        s = re.sub(r"(?<!\\)\\\\(?=[,;:!{}|])", lambda _m: "\\", s)  # spacing and brace commands were escaped with the rest
    return re.sub(r"(?<!\\)\\\\([A-Za-z]{2,})", r"\\\1", s)


def clean_candidate_line(raw: str) -> str | None:
    s = raw.strip()
    if not s:
        return None
    if s.startswith("```") or s.startswith("#"):
        return None
    s = _LEAD_NUM_RE.sub("", s).strip()
    # Strip JSON-like surrounding quotes or trailing commas if model emitted array lines
    if len(s) >= 2 and s[0] == '"' and (s[-1] == '"' or s.endswith('",')):
        s = s[:-1] if s.endswith(",") else s
        try:
            decoded = json.loads(s)
            if isinstance(decoded, str):
                s = decoded.strip()
        except Exception:
            s = s.strip('"').strip()
    # Strip inline/display math delimiters
    if s.startswith(r"\[") and s.endswith(r"\]"):
        s = s[2:-2].strip()
    if s.startswith(r"\(") and s.endswith(r"\)"):
        s = s[2:-2].strip()
    s = s.strip("$").strip()
    if not s or len(s) < 5 or len(s) > 220:
        return None
    # Reject accidental double-escaped backslashes like \\frac (keep valid row separator \\)
    s = _undouble_backslashes(s)
    # Normalize common aliases into clean standard LaTeX
    s = re.sub(r"\\(le|ge|ne)(?![A-Za-z])", r"\\\1q", s)
    s = re.sub(r"\\to(?![A-Za-z])", r"\\rightarrow", s)
    s = s.replace(r"\dfrac", r"\frac").replace(r"\tfrac", r"\frac")
    s = _LEFT_RIGHT_RE.sub("", s)
    s = _MULTI_SPACE_RE.sub(" ", s).strip()
    if _FORBIDDEN_RE.search(s):
        return None
    if not _balanced_braces(s):
        return None
    # Reject lines that look like English commentary rather than math
    stripped_no_text = _strip_text_blocks(s)
    for m in _BAD_PROSE_RE.finditer(stripped_no_text):
        word = m.group(0)
        if word not in _ALLOWED_PLAIN_WORDS:
            return None
    return s


def validate_prompt(
    raw_line: str,
    if_tok: InkForgeTokenizer,
    v3_tok: LatexTokenizerV3,
    *,
    min_tokens: int = 5,
    max_tokens: int = 110,
) -> dict[str, Any] | None:
    s = clean_candidate_line(raw_line)
    if s is None:
        return None
    sp = parse_unimer_prompt(s, if_tok)
    if sp is None:
        return None
    if_toks = tokenize_inkforge(sp.latex)
    if len(if_toks) < min_tokens or len(if_toks) > max_tokens:
        return None
    if if_tok.has_unk(sp.latex):
        return None
    std3 = safe_standardize_v3(sp.latex)
    if not std3:
        return None
    toks3 = tokenize_latex(std3)
    if len(toks3) < min_tokens or len(toks3) > min(MAX_BODY_TOKENS_V3, max_tokens + 20):
        return None
    if v3_tok.has_unk(std3):
        return None
    canon_key = detokenize_inkforge(if_toks)
    return {
        "latex": sp.latex,
        "normalized_latex": canon_key,
        "std_v3": std3,
        "kind": sp.kind,
        "token_len": len(if_toks),
        "canon_key": canon_key,
    }


def build_generation_prompt(
    cat: dict[str, Any],
    rng: random.Random,
    per_call: int,
) -> str:
    subtopic = rng.choice(cat["subtopics"])
    palette = rng.choice(cat["palettes"])
    length_profile = cat.get("length_profile") or rng.choice([
        "compact (8-22 symbols, crisp and dense)",
        "medium (18-45 symbols, realistic notebook equation)",
        "rich/challenging (35-75 symbols, multi-term or nested expression)",
    ])
    style_hint = rng.choice([
        "university homework / exam problems",
        "handwritten lecture notes and derivations",
        "research paper identities and lemmas",
        "problem-set expressions with varied numeric constants and subscripts",
    ])

    extra_rule = ""
    if "pure matrix only" in subtopic:
        extra_rule = (
            "IMPORTANT: Every line in this batch must be a PURE matrix environment "
            "(\\begin{bmatrix}...\\end{bmatrix}, \\begin{pmatrix}...\\end{pmatrix}, or "
            "\\begin{vmatrix}...\\end{vmatrix}) with 2 to 4 rows and 1 to 4 columns, "
            "NO prefix like `A =` and NO extra text outside the matrix.\n"
        )
    elif cat["name"] == "piecewise_cases_and_logic" and "cases" in subtopic:
        extra_rule = (
            "IMPORTANT: Format each piecewise function as `f(x) = \\begin{cases} expr1 & \\text{if } cond1 \\\\ "
            "expr2 & \\text{otherwise} \\end{cases}` (2 or 3 branches, keep each cell short and clean).\n"
        )
    elif cat["name"] == "multiline_derivations" or "separated by \\\\" in subtopic:
        extra_rule = (
            "IMPORTANT: Put each 2-line or 3-line derivation on ONE output line separated by ` \\\\ ` "
            "(for example: `3x - 7 = 2x + 5 \\\\ x = 12`). Do NOT use \\begin{aligned} or `&`.\n"
        )
    elif cat["name"] == "compact_short_drills":
        extra_rule = (
            "IMPORTANT: Keep EVERY expression VERY SHORT (between 4 and 14 symbols/tokens total). "
            "Do NOT write long multi-term equations.\n"
        )
    elif cat["name"] == "long_complex_expressions":
        extra_rule = (
            "IMPORTANT: Make EVERY expression LONG and multi-term (55 to 95 tokens, 100 to 200 characters) "
            "on a single line (no `\\\\` line breaks).\n"
        )

    max_chars_hint = 210 if cat["name"] == "long_complex_expressions" else 160
    return (
        f"Generate exactly {per_call} DISTINCT, mathematically realistic LaTeX math expressions.\n"
        f"Category goal: {cat['goal']}\n"
        f"Specific focus for this batch: {subtopic}.\n"
        f"Style context: {style_hint}.\n"
        f"Target complexity: {length_profile}.\n"
        f"Encourage heavy, natural use of symbols from: {palette}.\n"
        f"{extra_rule}"
        "Strict formatting rules:\n"
        "- Output ONLY raw LaTeX expressions, ONE expression per line.\n"
        "- NO numbering (no `1.`), NO bullet points, NO `$` delimiters, NO markdown code fences, NO explanations.\n"
        "- Use standard LaTeX commands only (NEVER use `\\left`, `\\right`, `\\dfrac`, `\\displaystyle`, "
        "`\\begin{aligned}`, `\\color`, `\\tag`, `\\pmod`, `\\bmod`, `\\sup`, `\\inf`, `\\coth`, `\\lg`, `\\overrightarrow`, or `\\mathsf`).\n"
        f"- Every expression must be unique, non-trivial, mathematically coherent, and <= {max_chars_hint} characters.\n"
    )


class RateLimiter:
    """Thread-safe pacing limiter targeting a maximum RPM."""

    def __init__(self, rpm: float) -> None:
        self.interval = 60.0 / max(1.0, rpm)
        self._lock = threading.Lock()
        self._next_ts = 0.0

    def acquire(self) -> None:
        with self._lock:
            now = time.monotonic()
            if now < self._next_ts:
                wait_s = self._next_ts - now
                self._next_ts += self.interval
            else:
                wait_s = 0.0
                self._next_ts = now + self.interval
        if wait_s > 0.0:
            time.sleep(wait_s)


class ApiError(RuntimeError):
    """A failed text-API call; `permanent` means that the same request can never succeed (bad key, no credit, unknown model)."""

    def __init__(self, message: str, *, permanent: bool = False) -> None:
        super().__init__(message)
        self.permanent = permanent


_PERMANENT_HTTP_CODES = frozenset({400, 401, 402, 403, 404, 405, 422})
_TRANSIENT_HTTP_CODES = frozenset({408, 409, 425, 429})


class FailureGuard:
    """Counts consecutive failed calls and says when to give up. Any success resets it. Thread-safe."""

    def __init__(self, max_consecutive: int = 25, max_consecutive_permanent: int = 3) -> None:
        self.max_consecutive = max_consecutive  # <= 0: never give up on transient errors
        self.max_permanent = max_consecutive_permanent
        self._lock = threading.Lock()
        self._n = 0
        self._n_permanent = 0

    def success(self) -> None:
        with self._lock:
            self._n = self._n_permanent = 0

    def failure(self, err: str, *, permanent: bool = False) -> str | None:
        """Record a failure; returns the reason to stop, or None to go on."""
        with self._lock:
            self._n += 1
            self._n_permanent = self._n_permanent + 1 if permanent else 0
            if self._n_permanent >= self.max_permanent:
                return f"{self._n_permanent} permanent API errors in a row, last: {err}"
            if 0 < self.max_consecutive <= self._n:
                return f"{self._n} failed API calls in a row, last: {err}"
            return None


def call_text_api(
    prompt: str,
    api_key: str,
    *,
    provider: str = "meta",
    model: str = "muse-ember-1.1",
    reasoning_effort: str | None = "minimal",
    temperature: float = 0.85,
    max_tokens: int = 3800,
    timeout: int = 90,
    max_retries: int = 4,
) -> str:
    url = META_API_URL if provider == "meta" else OPENROUTER_URL
    headers = {
        "Authorization": f"Bearer {api_key}",
        "Content-Type": "application/json",
        "User-Agent": "inkforge-prompt-bank-v4",
    }
    if provider == "openrouter":
        headers["HTTP-Referer"] = "https://github.com/inktex-ml/inkforge"
        headers["X-Title"] = "InkForge Targeted Prompt Bank"

    payload: dict[str, Any] = {
        "model": model,
        "temperature": temperature,
        "max_tokens": max_tokens,
        "messages": [{"role": "user", "content": prompt}],
    }
    if provider == "meta" and reasoning_effort:
        payload["reasoning_effort"] = reasoning_effort

    body = json.dumps(payload).encode("utf-8")
    last_err: Exception | None = None
    for attempt in range(max_retries):
        req = urllib.request.Request(url, data=body, headers=headers, method="POST")
        try:
            with urllib.request.urlopen(req, timeout=timeout) as resp:
                data = json.loads(resp.read().decode("utf-8"))
            choices = data.get("choices") or []
            if not choices:
                raise RuntimeError(f"Empty choices in API response: {str(data)[:200]}")
            content = choices[0].get("message", {}).get("content", "")
            if isinstance(content, list):
                content = "\n".join(
                    str(part.get("text", "")) for part in content if isinstance(part, dict)
                )
            return str(content or "")
        except urllib.error.HTTPError as e:
            err_txt = ""
            try:
                err_txt = e.read().decode("utf-8", errors="ignore")[:240]
            except Exception:
                pass
            last_err = ApiError(f"HTTP {e.code}: {err_txt}", permanent=e.code in _PERMANENT_HTTP_CODES)
            if e.code in _TRANSIENT_HTTP_CODES or e.code >= 500:
                time.sleep(min(20.0, 1.5 * (2**attempt) + random.uniform(0.0, 0.8)))
                continue
            raise last_err
        except Exception as e:
            last_err = e
            time.sleep(min(15.0, 1.0 * (2**attempt) + random.uniform(0.0, 0.5)))
    raise ApiError(f"API call failed after {max_retries} retries: {last_err}")


def load_existing_bank(out_path: Path) -> tuple[set[str], Counter[str], Counter[str], int, int]:
    seen: set[str] = set()
    cat_counts: Counter[str] = Counter()
    kind_counts: Counter[str] = Counter()
    tok_len_sum = 0
    total = 0
    if not out_path.is_file():
        return seen, cat_counts, kind_counts, 0, 0
    with out_path.open("r", encoding="utf-8") as f:
        for line in f:
            line = line.strip()
            if not line:
                continue
            try:
                rec = json.loads(line)
            except Exception:
                continue
            key = rec.get("normalized_latex") or detokenize_inkforge(
                tokenize_inkforge(rec.get("latex", ""))
            )
            if key:
                seen.add(key)
            cat_counts[rec.get("category", "unknown")] += 1
            kind_counts[rec.get("kind", "unknown")] += 1
            tok_len_sum += int(rec.get("token_len", 0))
            total += 1
    return seen, cat_counts, kind_counts, tok_len_sum, total


def generate_bank(
    *,
    out_path: Path,
    target_count: int,
    api_key: str,
    preset: str = "core",
    dedup_existing: list[Path] | None = None,
    provider: str = "meta",
    model: str = "muse-ember-1.1",
    reasoning_effort: str | None = "minimal",
    rpm: float = 60.0,
    workers: int = 10,
    per_call: int = 80,
    max_calls: int = 0,
    max_consecutive_failures: int = 25,
    seed: int = 20261209,
    inkforge_tok_path: Path = DEFAULT_INKFORGE_TOK,
    v3_tok_path: Path = DEFAULT_V3_TOK,
) -> dict[str, Any]:
    out_path.parent.mkdir(parents=True, exist_ok=True)
    if_tok = InkForgeTokenizer.load(inkforge_tok_path)
    v3_tok = LatexTokenizerV3.load(v3_tok_path)
    active_cats = PRESETS[preset]

    seen, cat_counts, kind_counts, tok_len_sum, total_kept = load_existing_bank(out_path)
    ext_dedup_n = 0
    for ext_path in dedup_existing or []:
        if ext_path.is_file() and ext_path.resolve() != out_path.resolve():
            ext_seen, _, _, _, _ = load_existing_bank(ext_path)
            seen.update(ext_seen)
            ext_dedup_n += len(ext_seen)

    total_weight = sum(c["weight"] for c in active_cats)
    cat_targets = {
        c["name"]: max(1, int(round(target_count * c["weight"] / total_weight)))
        for c in active_cats
    }
    cat_by_name = {c["name"]: c for c in active_cats}
    id_prefix = "muse_stem_v4" if preset == "core" else f"muse_stem_v4_{preset}"
    src_name = "muse_ember_1.1_targeted_v4" if preset == "core" else f"muse_ember_1.1_{preset}_v4"

    print(
        f"[prompt-bank:{preset}] starting | existing={total_kept} | ext_dedup={ext_dedup_n} | target={target_count} | "
        f"provider={provider} model={model} effort={reasoning_effort} rpm={rpm} workers={workers}",
        flush=True,
    )

    limiter = RateLimiter(rpm)
    state_lock = threading.Lock()
    stats: dict[str, Any] = {
        "calls_ok": 0,
        "calls_err": 0,
        "raw_lines": 0,
        "accepted_new": 0,
        "dup_skipped": 0,
        "invalid_skipped": 0,
        "kind_counts": Counter(kind_counts),
        "cat_counts": Counter(cat_counts),
        "token_len_sum": tok_len_sum,
    }
    in_flight_cat: Counter[str] = Counter()
    t_start = time.perf_counter()

    def pick_next_category(call_idx: int) -> dict[str, Any] | None:
        with state_lock:
            if total_kept >= target_count:
                return None
            # Include expected yield of in-flight calls so all active categories advance evenly
            best_score = -1e9
            best_name = active_cats[call_idx % len(active_cats)]["name"]
            for idx, c in enumerate(active_cats):
                name = c["name"]
                tgt = cat_targets[name]
                est_cur = stats["cat_counts"][name] + in_flight_cat[name] * int(per_call * 0.70)
                deficit_frac = (tgt - est_cur) / float(tgt)
                # Tiny round-robin tie-breaker
                tie = ((idx - call_idx) % len(active_cats)) * 1e-6
                score = deficit_frac - tie
                if score > best_score:
                    best_score = score
                    best_name = name
            in_flight_cat[best_name] += 1
            return cat_by_name[best_name]

    next_call_idx = 0
    guard = FailureGuard(max_consecutive_failures)
    abort_reason: str | None = None

    def worker_step(call_idx: int) -> tuple[int, str, list[dict[str, Any]], int, int, str | Exception | None]:
        cat = pick_next_category(call_idx)
        if cat is None:
            return call_idx, "", [], 0, 0, "done"
        rng = random.Random(seed + call_idx * 10007)
        prompt = build_generation_prompt(cat, rng, per_call)
        limiter.acquire()
        try:
            text = call_text_api(
                prompt,
                api_key,
                provider=provider,
                model=model,
                reasoning_effort=reasoning_effort,
                max_tokens=4800 if cat["name"] == "long_complex_expressions" else 3800,
            )
        except Exception as e:
            return call_idx, cat["name"], [], 0, 0, e

        lines = [ln for ln in text.splitlines() if ln.strip()]
        if not lines:
            return call_idx, cat["name"], [], 0, 0, ApiError("empty reply")
        valid_items: list[dict[str, Any]] = []
        invalid_n = 0
        min_tok = int(cat.get("min_tokens", 5))
        max_tok = int(cat.get("max_tokens", 110))
        for ln in lines:
            parsed = validate_prompt(ln, if_tok, v3_tok, min_tokens=min_tok, max_tokens=max_tok)
            if parsed is None:
                invalid_n += 1
            else:
                valid_items.append(parsed)
        return call_idx, cat["name"], valid_items, len(lines), invalid_n, None

    stop_flag = False
    with out_path.open("a", encoding="utf-8") as fout, ThreadPoolExecutor(max_workers=workers) as ex:
        in_flight = set()

        def submit_more() -> None:
            nonlocal next_call_idx
            while not stop_flag and len(in_flight) < workers * 2:
                if max_calls > 0 and next_call_idx >= max_calls:
                    break
                with state_lock:
                    if total_kept >= target_count:
                        break
                fut = ex.submit(worker_step, next_call_idx)
                in_flight.add(fut)
                next_call_idx += 1

        submit_more()
        while in_flight:
            done_now = []
            for fut in as_completed(in_flight):
                done_now.append(fut)
                break
            for fut in done_now:
                in_flight.remove(fut)
                call_idx, cat_name, valid_items, raw_n, invalid_n, err = fut.result()
                if cat_name:
                    with state_lock:
                        in_flight_cat[cat_name] = max(0, in_flight_cat[cat_name] - 1)
                if err == "done":
                    stop_flag = True
                    continue
                if err is not None:
                    stats["calls_err"] += 1
                    print(f"[prompt-bank] call={call_idx} cat={cat_name} ERROR: {err}", flush=True)
                    reason = guard.failure(str(err), permanent=getattr(err, "permanent", False))
                    if reason is not None and abort_reason is None:
                        abort_reason = reason
                        stop_flag = True
                        # Queued calls would fail too; the running ones are drained by this loop, so nothing they return is lost
                        in_flight = {f for f in in_flight if not f.cancel()}
                    submit_more()
                    continue

                guard.success()
                stats["calls_ok"] += 1
                stats["raw_lines"] += raw_n
                stats["invalid_skipped"] += invalid_n

                added_this_call = 0
                dups_this_call = 0
                with state_lock:
                    for item in valid_items:
                        if total_kept >= target_count:
                            stop_flag = True
                            break
                        key = item["canon_key"]
                        if key in seen:
                            dups_this_call += 1
                            continue
                        seen.add(key)
                        total_kept += 1
                        added_this_call += 1
                        stats["accepted_new"] += 1
                        stats["cat_counts"][cat_name] += 1
                        stats["kind_counts"][item["kind"]] += 1
                        stats["token_len_sum"] += item["token_len"]
                        rec = {
                            "id": f"{id_prefix}:{total_kept:06d}",
                            "latex": item["latex"],
                            "normalized_latex": item["normalized_latex"],
                            "std_v3": item["std_v3"],
                            "category": cat_name,
                            "kind": item["kind"],
                            "token_len": item["token_len"],
                            "split": "train",
                            "source": src_name,
                        }
                        fout.write(json.dumps(rec, ensure_ascii=False) + "\n")
                    stats["dup_skipped"] += dups_this_call
                    fout.flush()

                if stats["calls_ok"] % 10 == 0 or total_kept >= target_count or (max_calls > 0 and stats["calls_ok"] == max_calls):
                    elapsed = max(0.1, time.perf_counter() - t_start)
                    rate_pm = 60.0 * stats["accepted_new"] / elapsed
                    calls_pm = 60.0 * stats["calls_ok"] / elapsed
                    valid_pct = 100.0 * (stats["accepted_new"] + stats["dup_skipped"]) / max(1, stats["raw_lines"])
                    uniq_pct = 100.0 * stats["accepted_new"] / max(1, stats["accepted_new"] + stats["dup_skipped"])
                    print(
                        f"[prompt-bank] total={total_kept}/{target_count} (+{stats['accepted_new']} new) | "
                        f"calls={stats['calls_ok']} ({calls_pm:.1f} RPM, err={stats['calls_err']}) | "
                        f"valid={valid_pct:.1f}% uniq={uniq_pct:.1f}% | {rate_pm:.0f} prompts/min | "
                        f"last={cat_name}(+{added_this_call})",
                        flush=True,
                    )
                submit_more()

    elapsed_total = time.perf_counter() - t_start
    summary = {
        "out_path": str(out_path),
        "total_prompts": total_kept,
        "new_prompts_this_run": stats["accepted_new"],
        "target_count": target_count,
        "provider": provider,
        "model": model,
        "reasoning_effort": reasoning_effort,
        "calls_ok": stats["calls_ok"],
        "calls_err": stats["calls_err"],
        "raw_lines": stats["raw_lines"],
        "invalid_skipped": stats["invalid_skipped"],
        "dup_skipped": stats["dup_skipped"],
        "elapsed_s": round(elapsed_total, 2),
        "prompts_per_min": round(60.0 * stats["accepted_new"] / max(0.1, elapsed_total), 1),
        "avg_token_len": round(stats["token_len_sum"] / max(1, total_kept), 2),
        "category_counts": dict(sorted(stats["cat_counts"].items())),
        "kind_counts": dict(sorted(stats["kind_counts"].items())),
        **({"aborted": abort_reason} if abort_reason is not None else {}),
    }
    summary_path = out_path.with_name(out_path.stem + "_summary.json")
    summary_path.write_text(json.dumps(summary, indent=2, ensure_ascii=False), encoding="utf-8")
    print(f"[prompt-bank] {'DONE' if abort_reason is None else 'ABORTED'} -> {out_path} ({total_kept} prompts) | summary -> {summary_path}", flush=True)
    return summary


def main() -> None:
    parser = argparse.ArgumentParser(description="Generate a targeted STEM hard-prompt bank via Meta Muse Ember 1.1")
    parser.add_argument("--out", type=Path, default=DEFAULT_OUT_PATH, help="Output JSONL path")
    parser.add_argument("--preset", choices=tuple(PRESETS.keys()), default="core", help="Category preset (core or expansion)")
    parser.add_argument("--dedup-existing", type=Path, nargs="*", default=None, help="Existing JSONL bank(s) to deduplicate against")
    parser.add_argument("--target-count", type=int, default=50000, help="Total unique verified prompts to bank")
    parser.add_argument("--provider", choices=("meta", "openrouter"), default="meta")
    parser.add_argument("--model", default=None, help="Model ID (default: muse-ember-1.1 for meta)")
    parser.add_argument("--reasoning-effort", default="minimal", help="Meta reasoning_effort (minimal/low/medium)")
    parser.add_argument("--rpm", type=float, default=60.0, help="Max requests per minute (default 60 to share 150 RPM)")
    parser.add_argument("--workers", type=int, default=6, help="Concurrent HTTP workers")
    parser.add_argument("--per-call", type=int, default=80, help="Target equations requested per call")
    parser.add_argument("--max-calls", type=int, default=0, help="Optional cap on API calls for smoke tests (0=unlimited)")
    parser.add_argument("--max-consecutive-failures", type=int, default=25, help="Stop after N failed calls in a row (0=never; permanent errors stop after 3)")
    parser.add_argument("--seed", type=int, default=20261209)
    parser.add_argument("--api-key-file", type=Path, default=None)
    parser.add_argument("--inkforge-tok", type=Path, default=DEFAULT_INKFORGE_TOK)
    parser.add_argument("--v3-tok", type=Path, default=DEFAULT_V3_TOK)
    args = parser.parse_args()

    env_vars = ("MODEL_API_KEY", "META_API_KEY") if args.provider == "meta" else ("OPENROUTER_API_KEY",)
    api_key = ""
    for ev in env_vars:
        api_key = os.environ.get(ev, "").strip()
        if api_key:
            break
    if not api_key and args.api_key_file and args.api_key_file.is_file():
        api_key = args.api_key_file.read_text(encoding="utf-8").strip()
    if not api_key:
        raise SystemExit(f"Missing {' / '.join(env_vars)} environment variable or --api-key-file.")

    model = args.model or ("muse-ember-1.1" if args.provider == "meta" else "meta/muse-ember-1.1:free")
    summary = generate_bank(
        out_path=args.out,
        target_count=args.target_count,
        api_key=api_key,
        preset=args.preset,
        dedup_existing=args.dedup_existing,
        provider=args.provider,
        model=model,
        reasoning_effort=args.reasoning_effort,
        rpm=args.rpm,
        workers=args.workers,
        per_call=args.per_call,
        max_calls=args.max_calls,
        max_consecutive_failures=args.max_consecutive_failures,
        seed=args.seed,
        inkforge_tok_path=args.inkforge_tok,
        v3_tok_path=args.v3_tok,
    )
    if summary.get("aborted"):
        raise SystemExit(f"[prompt-bank] Stopped early: {summary['aborted']}. {summary['new_prompts_this_run']} new prompts were saved; rerun to resume.")


if __name__ == "__main__":
    main()
