import Foundation

/// The kinds of slips that the checker knows by name.
public enum MistakeKind: String, CaseIterable, Sendable {
    // Numbers and signs
    case arithmetic, wrongSign, coefficient, missingTerm, extraTerm, rounding, degreesOrRadians, percentage, units, vectors
    // Rewriting
    case minusNotDistributed, partialDistribution, unlikeTerms, powerOfSum, crossTerm, factoring, completingSquare, orderOfOperations
    // Fractions
    case addedFractions, illegalCancel, invertedWrongFraction, fractionScaling, divisionByZero
    // Powers, roots, logarithms
    case multipliedExponents, addedExponents, negativeExponent, fractionalExponent, powerOfProduct, zeroExponent, rootOfSum, rootOfSquare, rootOfProduct
    case logOfSum, logOfProduct, logOfPower, logQuotient, logBase, logCancel
    // Functions
    case functionOfSum, trigIdentity, trigValue, functionIsNotFactor, absoluteValue
    // Equations
    case signOnMoving, oneSided, wrongInverse, partOfSideDivided, crossMultiplication, clearedOneTerm, zeroProduct, quadraticFormula, differentSolution, substitution
    case lostSolution, missingPlusMinus, extraneousSolution, squaringAddsSolutions, noSolution, contradiction
    // Inequalities
    case inequalityFlip, inequalityStrictness, inequalityRegion, domain, excludedValue
    // Differentiation
    case powerRule, chainRule, productRule, quotientRule, constantRule, trigDerivative, exponentialDerivative, logDerivative, implicitDerivative, derivative
    // Integration
    case missingConstant, integralPowerRule, integralFactor, differentiatedInstead, integralSign, boundsSwapped, boundsNotChanged, integral, byParts, differentialEquation
    // Limits and sums
    case limitIndeterminate, limitAtInfinity, limit, series
    // Matrices, vectors, complex numbers
    case determinant, matrixProduct, matrixEntry, coordinates, matrixShape, dotProduct, crossProduct, vectorLength, imaginarySquare, complexNumber, modular, sets
    // Everything else
    case notEqual, counting, probability, handwriting, graphLabel, axisLabel

    /// The heading that the page shows for it.
    public var title: String {
        switch self {
        case .arithmetic: return "Arithmetic"
        case .wrongSign: return "Sign"
        case .coefficient: return "Coefficient"
        case .missingTerm: return "Missing term"
        case .extraTerm: return "Extra term"
        case .rounding: return "Rounding"
        case .degreesOrRadians: return "Degrees or radians"
        case .minusNotDistributed: return "Minus sign and brackets"
        case .partialDistribution: return "Expanding brackets"
        case .unlikeTerms: return "Unlike terms"
        case .powerOfSum: return "Power of a sum"
        case .crossTerm: return "Middle term"
        case .factoring: return "Factorising"
        case .completingSquare: return "Completing the square"
        case .orderOfOperations: return "Order of operations"
        case .addedFractions: return "Adding fractions"
        case .illegalCancel: return "Cancelling"
        case .invertedWrongFraction: return "Dividing fractions"
        case .fractionScaling: return "Common denominator"
        case .divisionByZero: return "Division by zero"
        case .multipliedExponents, .addedExponents, .powerOfProduct: return "Exponent rules"
        case .negativeExponent: return "Negative exponent"
        case .fractionalExponent: return "Fractional exponent"
        case .zeroExponent: return "Zero exponent"
        case .rootOfSum: return "Root of a sum"
        case .rootOfSquare: return "Root of a square"
        case .rootOfProduct: return "Root of a product"
        case .logOfSum, .logOfProduct, .logOfPower, .logQuotient, .logCancel: return "Logarithm rules"
        case .logBase: return "Logarithm base"
        case .functionOfSum: return "Function of a sum"
        case .trigIdentity: return "Trig identity"
        case .trigValue: return "Trig value"
        case .functionIsNotFactor: return "Functions are not factors"
        case .absoluteValue: return "Absolute value"
        case .signOnMoving: return "Moving a term"
        case .oneSided: return "Both sides"
        case .wrongInverse: return "Inverse operation"
        case .partOfSideDivided: return "Dividing every term"
        case .crossMultiplication: return "Cross-multiplying"
        case .clearedOneTerm: return "Clearing fractions"
        case .zeroProduct: return "Roots from factors"
        case .quadraticFormula: return "Quadratic formula"
        case .differentSolution: return "Solution"
        case .substitution: return "Substituting"
        case .lostSolution: return "Lost solution"
        case .missingPlusMinus: return "Missing ±"
        case .extraneousSolution: return "Extraneous solution"
        case .squaringAddsSolutions: return "Squaring both sides"
        case .noSolution: return "Number of solutions"
        case .contradiction: return "Contradiction"
        case .inequalityFlip: return "Inequality sign"
        case .inequalityStrictness: return "Endpoints"
        case .inequalityRegion: return "Solution interval"
        case .domain: return "Domain"
        case .excludedValue: return "Excluded value"
        case .powerRule: return "Power rule"
        case .chainRule: return "Chain rule"
        case .percentage: return "Percentage"
        case .units: return "Units"
        case .vectors: return "Vectors"
        case .productRule: return "Product rule"
        case .quotientRule: return "Quotient rule"
        case .constantRule: return "Derivative of a constant"
        case .trigDerivative: return "Trig derivative"
        case .exponentialDerivative: return "Exponential derivative"
        case .logDerivative: return "Logarithm derivative"
        case .implicitDerivative: return "Implicit differentiation"
        case .derivative: return "Derivative"
        case .missingConstant: return "Constant of integration"
        case .integralPowerRule: return "Power rule for integrals"
        case .integralFactor: return "Factor in an integral"
        case .differentiatedInstead: return "Integral, not derivative"
        case .integralSign: return "Sign of an integral"
        case .boundsSwapped: return "Bounds"
        case .boundsNotChanged: return "Bounds after substitution"
        case .integral: return "Integral"
        case .byParts: return "Integration by parts"
        case .differentialEquation: return "Differential equation"
        case .limitIndeterminate: return "Indeterminate form"
        case .limitAtInfinity: return "Limit at infinity"
        case .limit: return "Limit"
        case .series: return "Sum"
        case .determinant: return "Determinant"
        case .matrixProduct: return "Matrix product"
        case .matrixEntry: return "Matrix entry"
        case .coordinates: return "Coordinates"
        case .dotProduct: return "Dot product"
        case .vectorLength: return "Length of a vector"
        case .matrixShape: return "Matrix size"
        case .crossProduct: return "Cross product"
        case .imaginarySquare: return "i² = −1"
        case .complexNumber: return "Complex numbers"
        case .modular: return "Modular arithmetic"
        case .sets: return "Sets"
        case .notEqual: return "Not equal"
        case .counting: return "Counting"
        case .probability: return "Probability"
        case .handwriting: return "Possible misreading"
        case .graphLabel: return "Graph label"
        case .axisLabel: return "Axis label"
        }
    }
}

/// A slip with the words for it. Maths in `hint` stands between dollar signs.
struct Mistake: Equatable, Sendable {
    var kind: MistakeKind
    var hint: String
    /// How likely it is compared with others that would explain the same line. Higher wins.
    var weight = 0
    /// Right if a sign is added that was left out.
    var isNotation = false
    /// The line has to look like the slip. The same value is not enough.
    var isLiteral = false
    /// Something may have been left out. A calculation that is plainly wrong is the better explanation.
    var isGuess = false
    /// The term that was moved with the wrong sign, as it stood before.
    var moved: Expr?

    init(_ kind: MistakeKind, _ hint: String, weight: Int = 0, isNotation: Bool = false, isLiteral: Bool = false, isGuess: Bool = false) {
        (self.kind, self.hint, self.weight, self.isNotation, self.isLiteral, self.isGuess) = (kind, hint, weight, isNotation, isLiteral, isGuess)
    }
}

/// What a line would be with one slip in it, and what it should be.
extension Expr {
    /// In a sentence.
    var inline: String { "$\(latex)$" }
}
