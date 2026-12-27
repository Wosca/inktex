import Foundation

/// What words around a formula mean for it.
extension Words {
    enum Role {
        /// "Solve the equation": something new starts.
        case task
        /// "Expand and simplify": a new task, or the name of the next step.
        case operation
        /// "subtract 3", "by the chain rule": says what was done.
        case remark
        /// "not", "more than", "remainder": changes what the formula says.
        case change
        /// "Var", "rank": works like a function.
        case function
        /// The name of a quantity, such as "area".
        case quantity
        case unknown
    }

    static func role(_ text: String) -> Role {
        let words = text.split(separator: " ").map(String.init)
        guard let first = words.first else { return .unknown }
        if tasks.contains(first) { return .task }
        if words.contains(where: changes.contains) { return operations.contains(first) ? .operation : .change }
        if words.contains(where: remarks.contains) || words.contains(where: results.contains) { return .remark }
        if operations.contains(first) { return .operation }
        if words.count == 1 { return functions.contains(first) ? .function : quantities.contains(first) ? .quantity : .unknown }
        return .unknown
    }

    /// "Subtract", "dividing by": what is done to both sides.
    static func isArithmetic(_ text: String) -> Bool {
        guard let first = text.split(separator: " ").first else { return false }
        return ["add", "adding", "subtract", "subtracting", "divide", "dividing", "multiply", "multiplying", "plus", "minus", "times", "square", "squaring", "addiere", "subtrahiere", "dividiere", "multipliziere"].contains(first)
    }

    /// "Simplify", "expand fully": behind them stands the expression to work on.
    static func posesExpression(_ text: String) -> Bool {
        let words = text.split(separator: " ")
        return words.count < 3 && words.first.map { ["simplify", "expand", "factor", "factorise", "factorize", "vereinfache", "vereinfachen", "faktorisiere", "simplifier", "simplifie", "développer", "développe", "factoriser", "simplificar", "simplifica", "factoriza", "desarrolla", "semplifica", "scomponi", "fattorizza", "sviluppa", "klammere", "zerlege"].contains(String($0)) } == true
            && !words.contains { ["out", "by", "using", "from"].contains(String($0)) }
    }

    enum Calculus { case derivative, integral }

    /// What "differentiate" and "find the integral of" ask for.
    static func calculus(_ text: String) -> Calculus? {
        for word in text.split(separator: " ") {
            if ["differentiate", "derivative", "derive", "ableiten", "ableitung", "leite", "dériver", "dérivée", "derivar", "derivada"].contains(word) { return .derivative }
            if ["integrate", "integral", "antiderivative", "integriere", "integrieren", "stammfunktion", "intégrer", "primitive", "integrar"].contains(word) { return .integral }
        }
        return nil
    }

    private static let tasks: Set<String> = [
        "solve", "find", "calculate", "compute", "evaluate", "determine", "prove", "show", "verify", "estimate", "compare", "state", "given", "let", "consider", "suppose", "assume", "define", "question", "exercise", "example", "problem", "task",
        "sketch", "draw", "what", "how", "löse", "lösen", "berechne", "berechnen", "bestimme", "bestimmen", "ermittle", "zeige", "beweise", "gegeben", "gesucht", "sei", "aufgabe", "beispiel", "résoudre", "calculer", "soit", "résous", "calcule",
        "resolver", "calcular", "resuelve", "calcula", "risolvi", "calcola", "résoudre", "halla", "hallar", "encuentra", "trouver", "trouve", "trova", "resolva", "calcule", "determine", "encontre", "oblicz", "rozwiąż", "bereken", "los",
    ]
    static let operations: Set<String> = [
        "simplify", "expand", "factor", "factorise", "factorize", "differentiate", "integrate", "write", "express", "convert", "rearrange", "make", "complete", "reduce", "round", "order", "work", "multiply", "divide", "add", "subtract", "square", "take",
        "cancel", "collect", "substitute", "apply", "vereinfache", "vereinfachen", "forme", "stelle", "kürze", "erweitere", "faktorisiere", "wandle", "simplifier", "développer", "factoriser", "simplifie", "développe", "simplificar", "simplifica", "factoriza",
        "desarrolla", "semplifica", "scomponi", "fattorizza", "sviluppa", "klammere", "zerlege", "subtrahiere", "addiere", "dividiere", "multipliziere",
    ]
    private static let remarks: Set<String> = [
        "subtracting", "subtracted", "adding", "added", "dividing", "divided", "multiplying", "multiplied", "squaring", "root", "roots", "both", "sides", "rule", "formula", "theorem", "identity", "law", "expanding", "expanded", "simplifying", "simplified",
        "factoring", "factorising", "cancelling", "canceling", "collecting", "rearranging", "using", "use", "substituting", "substitution", "bracket", "brackets", "parentheses", "denominator", "definition", "since", "by", "check", "checked", "correct",
        "verified", "rounded", "dp", "sf", "decimal", "approximately", "exact", "inverse", "logs", "subtrahieren", "addieren", "dividieren", "multiplizieren", "quadrieren", "wurzel", "ziehen", "ausklammern", "ausmultiplizieren", "zusammenfassen", "kürzen",
        "regel", "kettenregel", "produktregel", "quotientenregel", "potenzregel", "formel", "satz", "gerundet", "probe", "pqformel", "mitternachtsformel", "einsetzen", "klammer", "klammern", "hauptnenner", "erweitern", "seiten",
    ]
    /// What stands in front of a result: `\text{Answer: }23`.
    static let results: Set<String> = ["answer", "solution", "result", "antwort", "lösung", "ergebnis", "réponse", "résultat", "respuesta", "resultado", "risposta"]
    private static let changes: Set<String> = [
        "not", "no", "never", "false", "wrong", "incorrect", "invalid", "reject", "rejected", "extraneous", "discard", "discarded", "ignore", "impossible", "cannot", "cant", "isnt", "doesnt", "dont", "unless", "except", "without", "only", "more", "less",
        "than", "least", "most", "per", "remainder", "rem", "rest", "r", "mod", "modulo", "div", "choose", "over", "off", "increase", "increased", "decrease", "decreased", "older", "younger", "twice", "half", "double", "or", "if", "otherwise", "else",
        "nicht", "kein", "keine", "falsch", "ungültig", "entfällt", "mehr", "weniger", "als", "ohne", "oder", "wenn", "sonst", "pas", "faux", "moins", "reste", "ou", "si", "infinity", "infinite", "const", "constant", "and", "und", "et",
    ]
    private static let functions: Set<String> = [
        "var", "cov", "corr", "std", "sd", "tr", "trace", "rank", "rang", "rg", "dim", "span", "ker", "im", "re", "res", "diag", "adj", "sign", "sgn", "sinc", "erf", "erfc", "rect", "tri", "gamma", "beta", "sup", "inf", "argmax", "argmin", "arg", "grad", "div",
        "curl", "rot", "vol", "deg", "ord", "eig", "spec", "id", "conv", "hom", "aut", "gal", "char", "supp", "card", "floor", "ceil", "trunc", "li", "si", "ci", "ei", "ln", "log", "exp", "col", "row", "null", "proj", "bin", "poisson", "exponential",
        "uniform", "normal", "bernoulli", "binomial", "pr", "prob", "kgv", "ggt", "lcm", "gcd", "hcf", "ppcm", "pgcd", "mcm", "mcd", "nullity", "dom", "ran", "range", "domain", "codim", "coker", "sech", "csch", "softmax", "prox", "cut", "dirichlet", "stable",
    ]
    /// Words that stand for a number on a page: `\text{Area}=5\cdot 3`.
    static let quantities: Set<String> = [
        "area", "volume", "perimeter", "circumference", "surface", "total", "sum", "difference", "product", "quotient", "mean", "average", "median", "mode", "speed", "velocity", "acceleration", "distance", "time", "cost", "price", "profit", "loss", "revenue",
        "income", "tax", "vat", "discount", "interest", "slope", "gradient", "height", "width", "length", "depth", "radius", "diameter", "base", "side", "rate", "mass", "weight", "force", "energy", "power", "work", "pressure", "density", "percentage",
        "probability", "score", "amount", "result", "value", "charge", "current", "voltage", "resistance", "frequency", "wavelength", "momentum", "temperature", "age", "salary", "balance", "ratio", "fläche", "flächeninhalt", "umfang", "volumen", "oberfläche",
        "summe", "differenz", "produkt", "mittelwert", "durchschnitt", "geschwindigkeit", "strecke", "weg", "zeit", "preis", "kosten", "gewinn", "steigung", "höhe", "breite", "länge", "radius", "durchmesser", "ergebnis", "aire", "périmètre", "somme", "vitesse",
        "prix", "área", "perímetro", "suma", "velocidad", "precio",
    ]

    /// Words between two statements that say the second follows from the first, as `normal` spells them ("d'où" without the apostrophe).
    static let conclusions: Set<String> = [
        "so", "then", "thus", "hence", "therefore", "gives", "giving", "which gives", "we get", "implies", "which implies", "it follows that", "which means", "means", "that is", "ie", "and so", "and hence", "and thus", "so that", "consequently", "folgt", "daraus folgt",
        "somit", "folglich", "daher", "deshalb", "damit", "also", "donc", "alors", "dou", "doù", "on a", "luego", "entonces", "por tanto", "por lo tanto", "quindi", "allora", "dunque", "logo", "portanto", "então", "dus", "więc", "zatem", "czyli", "tedy", "alltså", "derfor", "dermed", "daarom", "ergo",
        "thats", "its", "so its", "leaving", "dh", "das heißt", "nämlich", "cestàdire", "càd", "es decir", "o sea", "ou seja", "isto é", "cioè", "ossia",
    ]
    /// "Somit folgt", "this means that" as one word for them all.
    static func joint(_ text: String) -> String {
        guard text.contains(" "), !conclusions.contains(text), !fillers.contains(text) else { return text }
        let words = text.split(separator: " ").map(String.init)
        return words.contains(where: joints.contains) && words.allSatisfy { joints.contains($0) || besideJoints.contains($0) } ? "so" : text
    }

    private static let joints: Set<String> = ["so", "then", "thus", "hence", "therefore", "follows", "means", "implies", "gives", "yields", "somit", "folgt", "folglich", "daher", "deshalb", "damit", "also", "ergibt", "donc", "alors", "luego", "entonces", "quindi", "allora", "portanto"]
    private static let besideJoints: Set<String> = ["and", "it", "this", "that", "which", "we", "get", "have", "obtain", "from", "is", "must", "be", "needed", "required", "necessary", "nötig", "erforderlich", "us", "und", "es", "sich", "daraus", "hieraus", "ist", "gilt", "sind", "wir", "erhalten", "nun", "dass", "on", "a", "obtient", "que", "se", "tiene", "si", "ha"]

    /// `\text{In 5 years: }12+5`, `\text{10\% of 50: }0.1\cdot 50`, `\text{Cost of 3 pens} = 3\cdot 2`: the number belongs to the words, as nothing is calculated or named in them.
    static func isIntroduction(_ text: String) -> Bool {
        guard text.hasSuffix(":") || costs.contains(String(normal(text).prefix { $0 != " " })), text.contains(where: \.isNumber), !text.replacingOccurrences(of: "\\%", with: "").contains(where: { "=<>+*/^\\_".contains($0) }) else { return false }
        // "for 3" may be about a letter, "price for 3" is not.
        let words = normal(text).split(separator: " "), rest = words.dropFirst(costs.contains(String(words.first ?? "")) ? words.count - 1 : 0)
        return words.contains { $0.count > 2 } && words.allSatisfy { $0.count > 1 || $0 == "a" } && !rest.contains { cases.contains(String($0)) } && !words.contains { changes.contains(String($0)) }
    }

    /// "aus" for "Aus II:" and "aus folgt" for "aus I folgt": which equation it was says no more than `(1)` in front of a line.
    static func withoutRows(_ text: String) -> String {
        let words = text.split { $0 == " " || $0 == ":" }.map(String.init), rest = words.filter { !["I", "II", "III", "IV"].contains($0) }
        guard rest.count < words.count, !rest.isEmpty, rest.allSatisfy({ fillers.contains(normal($0)) || conclusions.contains(normal($0)) }) else { return normal(text) }
        return normal(rest.joined(separator: " "))
    }

    /// Quantities of a number of things. "The sum of 3 and 4" is calculated.
    private static let costs: Set<String> = ["cost", "costs", "price", "area", "volume", "perimeter", "weight", "mass", "length", "distance", "time", "money", "kosten", "preis", "fläche", "gewicht", "strecke", "prix", "aire", "precio", "costo"]

    /// What is never negative
    static let sizes: Set<String> = [
        "width", "length", "height", "depth", "radius", "diameter", "side", "sides", "distance", "area", "perimeter", "volume", "mass", "weight", "age", "price", "cost", "breite", "länge", "höhe", "tiefe", "seite", "seiten", "abstand", "strecke",
        "fläche", "umfang", "volumen", "masse", "gewicht", "alter", "preis", "anzahl", "largeur", "longueur", "hauteur", "côté", "rayon", "âge", "prix", "ancho", "largo", "altura", "lado", "edad", "precio",
        "edge", "kante", "kantenlänge", "seitenlänge", "seitenlängen", "arête", "arista",
    ]
    /// Shapes with one size: `\text{Quadrat: }a^{2} = 81`
    private static let shapes: Set<String> = ["square", "cube", "circle", "sphere", "quadrat", "würfel", "kreis", "kugel", "carré", "cercle", "cuadrado", "cubo", "quadrato", "vierkant", "kubus"]

    /// The letters that stand for a size: `\text{width }w`, `x\text{ be the length}`, `x = \text{Breite}`
    static func sizes(in tokens: [String]) -> Set<String> {
        func isSize(_ i: Int) -> Bool { tokens.indices.contains(i) && tokens[i].first == "\"" && (shapes.contains(tokens[i].dropFirst().trimmingCharacters(in: CharacterSet(charactersIn: " :."))) || tokens[i].dropFirst().split(separator: " ").contains { sizes.contains(String($0)) }) }
        return Set(tokens.indices.filter { i in
            ExpressionParser.isLetter(tokens[i]) && (isSize(i - 1) || i > 1 && tokens[i - 1] == ":" && isSize(i - 2) || isSize(i + 1) && (i + 2 == tokens.count || Relation(rawValue: tokens[i + 2]) == nil) || i + 2 < tokens.count && tokens[i + 1] == "=" && isSize(i + 2) || i > 1 && tokens[i - 1] == "=" && isSize(i - 2) && i + 1 == tokens.count)
        }.map { tokens[$0] })
    }

    /// "for" and the like before a name: `2x=6 \text{ for } x` says what is looked for.
    static let namesFollow: Set<String> = [
        "for", "for all", "for any", "for every", "solve for", "solved for", "with respect to", "wrt", "in terms of", "as a function of", "find", "für", "nach", "löse nach", "auflösen nach", "pour", "para",
    ]
    /// Between what is looked for and the equation: `\text{Find }x\text{ if }2x+1 = 7`.
    static let besideTargets: Set<String> = [
        "if", "when", "where", "from", "in", "given", "given that", "such that", "so that", "for which", "aus", "wenn", "falls", "mit", "so dass", "sodass", "gilt", "in der gleichung", "si", "tel que", "tels que", "dans", "tal que", "tales que", "en", "se", "tale che", "in cui",
    ]
    /// A number behind these belongs to the words: `\text{Expand by }4`.
    static let beforeNumbers: Set<String> = ["by", "with", "to", "mit", "durch", "auf", "um", "par", "avec", "por", "con", "per"]
    /// Between a part and the whole: `\frac{3}{4}\text{ of }20`.
    static let ofs: Set<String> = ["of", "of the", "von", "vom", "von den", "de", "du", "des", "di", "del", "van"]
    /// "is" between a calculation and its result
    static let verbs: Set<String> = ["is", "are", "makes", "ist", "sind", "macht", "ergibt", "est", "sont", "font", "es", "son", "è", "sono"]
    static let signs = [
        "equals": "=", "is equal to": "=", "equal to": "=", "ist gleich": "=", "gleich": "=", "égale": "=", "est égal à": "=", "es igual a": "=", "times": "\\cdot", "multiplied by": "\\cdot", "mal": "\\cdot", "fois": "\\cdot", "por": "\\cdot",
        "divided by": "\\div", "geteilt durch": "\\div", "durch": "\\div", "plus": "+", "minus": "-", "is less than": "<", "is greater than": ">", "is more than": ">", "is approximately": "\\approx", "ist ungefähr": "\\approx",
    ]
    /// Names of the greatest common divisor and the least common multiple.
    static let divisors = [
        "gcd": "\\gcd", "hcf": "\\gcd", "gcf": "\\gcd", "ggt": "\\gcd", "pgcd": "\\gcd", "mcd": "\\gcd", "lcm": "\\lcm", "kgv": "\\lcm", "ppcm": "\\lcm", "mcm": "\\lcm",
    ]
    /// The two sides of an equation.
    static let sides = [
        "LHS": "LHS", "RHS": "RHS", "LS": "LHS", "RS": "RHS", "L.H.S.": "LHS", "R.H.S.": "RHS", "L.H.S": "LHS", "R.H.S": "RHS", "L.S.": "LHS", "R.S.": "RHS", "LEFT SIDE": "LHS", "RIGHT SIDE": "RHS", "LEFT HAND SIDE": "LHS", "RIGHT HAND SIDE": "RHS",
        "LEFT-HAND SIDE": "LHS", "RIGHT-HAND SIDE": "RHS", "LINKE SEITE": "LHS", "RECHTE SEITE": "RHS",
    ]

    /// The integrating factor of a differential equation.
    static let integratingFactors: Set<String> = ["I.F.", "I.F", "INTEGRATING FACTOR", "INTEGRIERENDER FAKTOR", "FACTEUR INTÉGRANT", "FACTOR INTEGRANTE", "FATTORE INTEGRANTE"]
    static let integratingFactor = "\\mathrm{IF}"

    // MARK: Labels

    private static let questions: Set<String> = [
        "q", "qu", "question", "ex", "exercise", "example", "problem", "prob", "task", "part", "no", "nr", "№", "nº", "n°", "number", "aufgabe", "aufg", "beispiel", "bsp", "teil", "teilaufgabe", "übung", "exercice", "ejercicio", "esercizio", "exercício", "opgave", "zadanie",
    ]
    private static let steps: Set<String> = ["step", "schritt", "étape", "paso", "eq", "eqn", "equation", "gleichung", "gl"]
    static let romans: Set<String> = ["ii", "iii", "iv", "vi", "vii", "viii", "ix"]

    /// How far a label such as `Q3`, `Ex. 2:`, `1.`, `b)`, `p. 24 ex. 3` or `Step 1:` at the start of a text goes, in bytes.
    static func label(_ text: String) -> (length: Int, isQuestion: Bool)? {
        // \text{II: } is the name of an equation, ii) the number of an exercise.
        if text.hasPrefix("I.F") || ["I", "II", "III", "IV"].contains(text.trimmingCharacters(in: [":", " ", "(", ")"])) { return nil }
        // \text{(1) + (2): } adds two rows.
        if text.hasPrefix("("), text.range(of: "^\\([0-9IV]{1,3}\\) ?[-+] ?[0-9]*[ ·*]*\\([0-9IV]{1,3}\\)", options: .regularExpression) != nil { return nil }
        // The page of a book, "zu a)"
        if let c = text.first, "SspPz".contains(c), let front = text.range(of: "^(([Ss]|[Pp]p?|[Pp]age|Seite)\\.? ?[0-9]{1,3}[ ,:]+|zu )", options: .regularExpression), let rest = label(String(text[front.upperBound...])) { return (text[..<front.upperBound].utf8.count + rest.length, true) }
        // "Ex 3.2 Q4:" and "Week 7, Ex. 2:" have two names.
        if let front = text.range(of: "^\\p{L}+\\.? ?[0-9]{1,3}([.][0-9]{1,3})?[ ,:]+(?=\\p{L})", options: .regularExpression), let rest = label(String(text[front.upperBound...])), questions.contains(String(text[front.upperBound...].prefix(while: \.isLetter)).lowercased()) {
            return (text[..<front.upperBound].utf8.count + rest.length, true)
        }
        let all = Array(text.utf8)
        func isLetter(_ i: Int) -> Bool { i < all.count && (all[i] >= 65 && all[i] <= 90 || all[i] >= 97 && all[i] <= 122 || all[i] >= 128) }
        func isDigit(_ i: Int) -> Bool { i < all.count && all[i] >= 48 && all[i] <= 57 }
        func skipSpace(_ i: inout Int) { while i < all.count, all[i] == 32 { i += 1 } }
        func word(_ i: Int) -> String { String(decoding: all[i..<((i...all.count).first { !isLetter($0) }!)], as: UTF8.self).lowercased() }
        var i = 0, isQuestion = false, isNamed = false, length: Int?
        let name = word(0)
        if questions.contains(name) || steps.contains(name) {
            (isQuestion, isNamed) = (questions.contains(name), true)
            i = name.utf8.count
            if i < all.count, all[i] == 46 { i += 1 }
            skipSpace(&i)
        } else if name.utf8.count > 2, role(name) == .unknown, !caseNames.contains(name), text.range(of: "^\\p{L}+\\.? ?[0-9]{1,3}[a-h]?[.:)]+ *$", options: .regularExpression) != nil {
            // "Zadanie 5." in any other language
            return (all.count, true)
        }
        // 3, 3a), (b), ii) and also 2. a)
        while i < all.count {
            let isOpen = all[i] == 40
            if isOpen { i += 1 }
            let start = i
            while isDigit(i) { i += 1 }
            let digits = i - start, rest = word(i)
            if rest.utf8.count == 1 && rest < "m" || digits == 0 && (rest == "i" || romans.contains(rest)) { i += rest.utf8.count } else if !rest.isEmpty { break }
            guard i > start, digits < 4 else { break }
            // "1.2 Solve"
            var isSection = false
            if digits > 0, digits == i - start, i + 1 < all.count, all[i] == 46, isDigit(i + 1) {
                var next = i + 1
                while isDigit(next) { next += 1 }
                var after = next
                skipSpace(&after)
                isSection = after == all.count || next < all.count && [41, 46, 58].contains(all[next]) || [.task, .operation].contains(role(word(after)))
                if isSection { i = next }
            }
            let end = i
            while i < all.count, [41, 46, 58].contains(all[i]) { i += 1 }
            let isClosed = i > end
            if isDigit(i) { break }
            guard isClosed || isSection || isNamed && length == nil && !isOpen else { break }
            var next = i
            skipSpace(&next)
            // "Example a = 3" is no label.
            if !isClosed, next < all.count, [43, 45, 60, 61, 62, 94].contains(all[next]) { break }
            length = i
            i = next
        }
        return length.map { ($0, isQuestion || !isNamed) }
    }
}
