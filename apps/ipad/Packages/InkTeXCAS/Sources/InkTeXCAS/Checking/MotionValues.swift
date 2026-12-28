import Foundation

/// `v(2) = 20` for `s(t) = 5t^{2}`, and `a(2)` for `v(t)` or `s(t)`: nobody has to write the derivative down first.
extension Derivation {
    /// `s` for the speed `v` once there is `s(t) = 5t^{2}`, and `v` or else `s` for the acceleration `a`.
    func motion(behind name: String) -> String? {
        guard name == "v" || name == "a", scope.functions[name] == nil, scope.values[name] == nil else { return nil }
        let names = (name == "a" ? ["v", "s", "x", "h", "y"] : ["s", "x", "h", "y"]).filter {
            guard let f = scope.functions[$0], f.parameters == ["t"], f.body.variables == ["t"] else { return false }
            return !f.body.usesCalculus && !f.body.hasUnknownFunction
        }
        return names.first == "v" || names.count == 1 ? names.first : nil
    }
}

extension Judge {
    func motionValue(_ chain: Chain, _ before: Derivation) -> [KnownValue] {
        guard case .apply(let name, 0, let places)? = chain.left?.expr, places.count == 1, places[0].variables.isEmpty, let source = before.motion(behind: name), let body = before.scope.functions[source]?.body else { return [] }
        let place = places[0], isTwice = name == "a" && source != "v", speed = body.differentiated(by: "t"), rate = isTwice ? speed.differentiated(by: "t") : speed
        func value(_ e: Expr) -> Expr { tidy(e.replacing("t", with: place)) }
        guard value(rate).number().isFinite else { return [] }
        let hint = "$\(name)$ is the \(isTwice ? "second derivative" : "derivative") of $\(source)$: differentiate $\(source)(t)$\(isTwice ? " twice" : "") and put in $t=\(place.latex)$."
        var slips: [KnownValue.Slip] = [.init(value(body), .derivative, hint)]
        if place.number() != 0, tidy(body.replacing("t", with: .zero)).number() == 0 { slips.append(.init(value(body) / place, .derivative, "This is only the mean over the whole time. " + hint)) }
        if isTwice { slips.append(.init(value(speed), .derivative, "This is $v(\(place.latex))$. " + hint)) }
        return [KnownValue(right: value(rate), slips: slips, isNamed: true)]
    }
}
