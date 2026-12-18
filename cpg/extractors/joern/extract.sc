// extract.sc — P1-04 production port of the S11 (P0-10) Joern extractor; the code below the header comment is the
// slice's, unchanged (equivalence before improvement, docs/plans/connected-code-graph-p1.md, "Equivalence before improvement").
//
// Contract: docs/plans/connected-code-graph-p0-2.md §4.4 (S11), bundle spec v1.3 + -spec2 v1.3.
// Run ONLY through the sandbox runner, in egress §7.3.1's `joern --script` form (runner-staged,
// hashed into sandbox.script.sha256, no `//>` directive anywhere in this file):
//
//   cpg/sandbox/offline-run.sh --backend container --mode offline --frontend joern \
//     --script-file cpg/extractors/joern/extract.sc --source <staged unit> --output <dir> \
//     -- --script /scripts/extract.sc --param cpgFile=/out/<parse auditId>.cpg.bin \
//        --param out=/out/@AUDIT_ID@.facts.jsonl --param lang=python|javascript
//
// What it does: for every non-external METHOD of the CPG it writes one JSONL "facts" file that
// normalize.py turns into a bundle. It emits CPG facts only (ids are Joern node ids; bundle ids
// are computed by normalize.py with ccg.ids):
//   m    method (name, fullName, span, AST parent)         t   type decl
//   p    parameter (Joern index)                           r   return statement
//   c    condition node (a CDG source)                     cs  call site (+ argument trees)
//   deco decorator application (Python lowering)          const  module/type-level assignment
//   d    data record candidates: THE PER-METHOD PROJECTION (REACHING_DEF walked backward from each
//        use point -- a call-site argument, a return, a condition -- through identifiers and
//        operators to the nearest point definitions: a parameter or a call result)
//   cb   controlledBy candidates: CDG walked from each point's statement to its condition nodes.
//        RAW: self-edges and repeated (point, cond) pairs are KEPT here and counted in the
//        "stats" record; normalize.py drops them (G-4, -spec2 §1.4) so the CPG shows they occur.
//   stats  timings (load, projection) and the per-method projection-time histogram
//
// Expression trees ("e"): {"o":"lit","c":code} {"o":"name","n":id} {"o":"attr","b":e,"f":field}
// {"o":"fmt","p":[e..]} {"o":"add","p":[e..]} {"o":"call","n":name} {"o":"unk","l":label}
// {"o":"cat","p":[e..]} (python implicit string concatenation) {"o":"format","b":receiver,"via":"call"|"block"} (python `x.format(..)`)
// Every output order is by (line, column, id) or by Joern's AST `order`; nothing depends on the
// order Joern returns nodes in (normalize.py re-sorts by the spec's keys anyway).
import io.shiftleft.codepropertygraph.generated.nodes._
import io.shiftleft.semanticcpg.language._
import scala.collection.mutable
import scala.collection.mutable.ArrayBuffer

@main def main(cpgFile: String, out: String, lang: String) = {
  val tStart = System.nanoTime
  importCpg(cpgFile)
  val tLoaded = System.nanoTime
  val w = new java.io.PrintWriter(new java.io.OutputStreamWriter(new java.io.FileOutputStream(out), "UTF-8"))
  def emit(o: ujson.Obj): Unit = { w.write(ujson.write(o)); w.write("\n") }

  def ip(n: StoredNode, k: String): Int = n.propertiesMap.get(k) match {
    case i: java.lang.Integer => i.intValue
    case _ => -1
  }
  def sp(n: StoredNode, k: String): String = n.propertiesMap.get(k) match {
    case s: String => s
    case _ => ""
  }
  def line(n: StoredNode): Int = ip(n, "LINE_NUMBER")
  def col(n: StoredNode): Int = ip(n, "COLUMN_NUMBER")
  def code(n: StoredNode): String = sp(n, "CODE")
  def isOp(c: Call): Boolean = c.name.startsWith("<operator>") || c.name.startsWith("<operators>")
  def opName(c: Call): String = c.name.stripPrefix("<operator>.")

  // ---- own-scope walk: AST descendants in `order`, never entering a nested METHOD / TYPE_DECL ----
  def kids(n: AstNode): List[AstNode] = n.astChildren.l.sortBy(x => (x.order, x.id))
  def ownWalk(n: AstNode): Iterator[AstNode] =
    Iterator.single(n) ++ kids(n).iterator.filter(k => !k.isInstanceOf[Method] && !k.isInstanceOf[TypeDecl]).flatMap(ownWalk)

  // Named (keyword) arguments carry ARGUMENT_NAME and argumentIndex -1 in Joern's model.
  def isArg(a: Expression): Boolean = a.argumentIndex >= 0 || a.argumentName.exists(_.nonEmpty)
  def isPos(a: Expression): Boolean = a.argumentIndex >= 1 || a.argumentName.exists(_.nonEmpty)

  // ---- assignment helpers ----
  def isAssign(c: Call): Boolean = c.name.startsWith("<operator>.assignment")
  def arg(c: Call, i: Int): Option[Expression] = c.argument.l.find(_.argumentIndex == i)
  def fieldOf(e: Expression): Option[String] = e match {
    case f: FieldIdentifier => Some(f.canonicalName)
    case _ => None
  }
  def litKey(e: Expression): Option[String] = e match {
    case l: Literal =>
      val s = l.code
      if (s.length >= 2 && (s.head == '"' || s.head == '\'') && s.last == s.head) Some(s.substring(1, s.length - 1)) else None
    case _ => None
  }

  val WILD = "*" // objFields' key for a computed dict key: flows into the whole object, never a field name
  // ---- object / dict literal lowering: BLOCK { tmp = {}; tmp.f = v; tmp["k"] = v; ...; tmp } ----
  // returns the (key, value-expression) pairs, in order, or None when `b` is not that shape.
  def objFields(b: Block, wild: Boolean = false): Option[List[(String, Expression)]] = {
    val cs = kids(b).collect { case e: Expression => e }
    if (cs.isEmpty) return None
    val assigns = cs.collect { case c: Call if isAssign(c) => c }
    if (assigns.isEmpty) return None
    // Python: `tmp = {}` first; JS/TS: LOCAL tmp, then `tmp.f = v` ..., and the block's value is `tmp` (last child)
    def initName(c: Call): Option[String] = (arg(c, 1), arg(c, 2)) match {
      case (Some(i: Identifier), Some(r: Call)) if Set("dictLiteral", "objectLiteral", "listLiteral", "alloc").contains(opName(r)) => Some(i.name)
      case _ => None
    }
    val tmp: String = initName(assigns.head).orElse(cs.last match { case i: Identifier => Some(i.name); case _ => None }) match {
      case Some(t) => t
      case None => return None
    }
    val fs = ArrayBuffer[(String, Expression)]()
    assigns.foreach { a =>
      (arg(a, 1), arg(a, 2)) match {
        case (Some(t: Call), Some(v)) if opName(t) == "fieldAccess" || opName(t) == "indexAccess" =>
          (arg(t, 1), arg(t, 2)) match {
            case (Some(base: Identifier), Some(k)) if base.name == tmp =>
              val key = if (opName(t) == "fieldAccess") fieldOf(k) else litKey(k)
              key.foreach(kk => fs += ((kk, v)))
              // a computed key (`{timer_key: value}`): both the key expression and the value flow into the object, whole
              if (wild && key.isEmpty && opName(t) == "indexAccess") { fs += ((WILD, k)); fs += ((WILD, v)) }
            case _ =>
          }
        case _ =>
      }
    }
    if (fs.isEmpty && initName(assigns.head).isEmpty) None else Some(fs.toList)
  }

  // ---- decorator application detection (Python lowering: `f = deco(METHOD_REF)` chains) ----
  // The chain calls are application plumbing, not call sites (bundle §5.6: decorators are records).
  val decoSkip = mutable.Set[Long]()

  def decoChain(e: Expression): Option[(List[Call], MethodRef)] = e match {
    case r: MethodRef => Some((Nil, r))
    case c: Call if !isOp(c) =>
      val a = c.argument.l.filter(_.argumentIndex == 1)
      if (a.size == 1) decoChain(a.head).map { case (cs, r) => (c :: cs, r) } else None
    case _ => None
  }

  // Python's frontend leaves METHOD_REF children on calls whose "function" is an attribute (type-recovery
  // artifacts, e.g. `list(shop.locales)`); a real function value passed as an argument is a METHOD_REF to a
  // method nested in the current one.
  var curFull: String = ""
  def isArtifactRef(a: AstNode): Boolean = a match {
    case r: MethodRef => !r.methodFullName.startsWith(curFull + ".") && !r.methodFullName.startsWith(curFull + ":")
    case _ => false
  }

  // ---- python `.format` ----
  // `x.format(..)` on a name is a plain call; on any other receiver it is lowered to `BLOCK { tmpN = receiver; tmpN.format(..) }`
  def loweredFormat(b: Block): Option[Expression] = kids(b).collect { case e: Expression => e } match {
    case List(a: Call, f: Call) if isOp(a) && isAssign(a) && !isOp(f) && f.name == "format" =>
      (arg(a, 1), arg(f, 0)) match {
        case (Some(t: Identifier), Some(r: Identifier)) if t.name == r.name && t.name.matches("tmp\\d+") => arg(a, 2)
        case _ => None
      }
    case _ => None
  }

  // ---- expression trees ----
  def ex(e: AstNode, d: Int): ujson.Value = {
    if (d > 6) return ujson.Obj("o" -> "unk", "l" -> "depth")
    e match {
      case l: Literal => ujson.Obj("o" -> "lit", "c" -> l.code)
      case i: Identifier => ujson.Obj("o" -> "name", "n" -> i.name)
      case c: Call if opName(c) == "fieldAccess" && isOp(c) =>
        (arg(c, 1), arg(c, 2)) match {
          case (Some(b), Some(f: FieldIdentifier)) => ujson.Obj("o" -> "attr", "b" -> ex(b, d + 1), "f" -> f.canonicalName)
          case _ => ujson.Obj("o" -> "unk", "l" -> "fieldAccess")
        }
      case c: Call if isOp(c) && opName(c) == "formatString" =>
        ujson.Obj("o" -> "fmt", "p" -> ujson.Arr.from(c.argument.l.sortBy(_.argumentIndex).map(a => ex(a, d + 1))))
      case c: Call if isOp(c) && (opName(c) == "addition") =>
        ujson.Obj("o" -> "add", "p" -> ujson.Arr.from(c.argument.l.sortBy(_.argumentIndex).map(a => ex(a, d + 1))))
      case c: Call if isOp(c) && opName(c) == "stringExpressionList" =>
        ujson.Obj("o" -> "cat", "p" -> ujson.Arr.from(c.argument.l.sortBy(_.argumentIndex).map(a => ex(a, d + 1))))
      case c: Call if lang == "python" && !isOp(c) && c.name == "format" && arg(c, 0).exists(_.isInstanceOf[Identifier]) =>
        ujson.Obj("o" -> "format", "b" -> ex(arg(c, 0).get, d + 1), "via" -> "call")
      case b: Block if lang == "python" && loweredFormat(b).isDefined =>
        ujson.Obj("o" -> "format", "b" -> ex(loweredFormat(b).get, d + 1), "via" -> "block")
      case c: Call if !isOp(c) => ujson.Obj("o" -> "call", "n" -> c.name)
      case c: Call => ujson.Obj("o" -> "unk", "l" -> c.name)
      case b: Block => ujson.Obj("o" -> "unk", "l" -> "block")
      case x => ujson.Obj("o" -> "unk", "l" -> x.label)
    }
  }

  // ---- receiver tag `rt` (5d) of a DYNAMIC_DISPATCH call: what lets the normalizer tell a typed resolution from a name link ----
  // Joern's NaiveCallLinker links such a call to every method of that name. A member call `p.m(x)` has the access `p.m` as its
  // receiver: `rt` is the typeFullName of the access's base (its first argument; "ANY" when untyped). A bare-identifier call `f(x)`
  // has the identifier as its receiver: `rt` is the label of the declaration it refers to (`METHOD_PARAMETER_IN`, `LOCAL`), because
  // a same-module function, a nested def and a parameter all have type ANY. No `rt`: a static call or any other receiver shape.
  def recvTag(c: Call): Option[String] =
    if (c.dispatchType != "DYNAMIC_DISPATCH") None
    else c.receiver.l.headOption match {
      case Some(r: Call) if isOp(r) && opName(r) == "fieldAccess" =>
        arg(r, 1).map(b => Some(sp(b, "TYPE_FULL_NAME")).filter(_.nonEmpty).getOrElse("ANY"))
      case Some(i: Identifier) => i._refOut.l.headOption.map(_.label)
      case _ => None
    }

  // ---- the projection ----
  // Which calls are call sites: non-operator calls, plus `<operator>.new` (TS), minus decorator plumbing.
  def isCallSite(c: Call): Boolean =
    !decoSkip.contains(c.id) && ((!isOp(c) && c.name.nonEmpty) || c.name == "<operator>.new")

  // A read of the process environment by subscript, `os.environ["X"]` (python): an operator call to Joern, emitted as a call site
  // `__getitem__` with the key as `a0` (packs/python-env). The mapping is known by its type (`from os import environ [as e]`,
  // `held = os.environ`) or by the access `<os>.environ`, which Joern leaves untyped. A written or deleted target is no read.
  val ENV_GETITEM = "os.py:<module>.environ.__getitem__"
  val ENV_TYPES = Set("os.py:<module>.environ", "os.py:<module>.<member>(environ)")
  def isEnvMapping(e: Expression): Boolean = e match {
    // a parameter is not the process environment by its name alone: WSGI's `environ` picks up the import's type
    case i: Identifier => ENV_TYPES.contains(sp(i, "TYPE_FULL_NAME")) && !i._refOut.l.exists(_.label == "METHOD_PARAMETER_IN")
    case c: Call if isOp(c) && opName(c) == "fieldAccess" =>
      arg(c, 2).flatMap(fieldOf).contains("environ") &&
        arg(c, 1).exists { case i: Identifier => i.name == "os" || sp(i, "TYPE_FULL_NAME") == "os.py:<module>"; case _ => false }
    case _ => false
  }
  def isEnvRead(c: Call): Boolean = lang == "python" && c.name == "<operator>.indexAccess" && arg(c, 1).exists(isEnvMapping) &&
    (c.astParent match {
      case p: Call if p.name == "<operator>.assignment" => !arg(p, 1).exists(_.id == c.id)
      case p: Call if p.name == "<operator>.delete" => false
      case _ => true
    })

  // R3 recognizer (closed, per language; the source text is not available here, so a call is recognised by the lowering shape
  // and never by "its name is absent from the source"): the iterator-protocol call the frontend writes for a `for` /
  // comprehension header. python: `__iter__` / `__next__` whose code starts with its receiver and either the receiver is a
  // frontend temp (`tmpN.__next__()`) or the call is assigned to one (`tmpN = raw.__iter__()`); javascript: `_iterator_N.next()`.
  // A user call `it.next()` or `next(it)` has a user receiver or none (and is not assigned to a temp), so it stays opaque.
  def isSynthLowering(c: Call): Boolean = {
    val recv = c.argument.l.filter(a => a.argumentIndex == (if (lang == "python") 0 else 1)).collectFirst { case i: Identifier => i }
    recv.exists { r =>
      if (!c.code.startsWith(r.name + ".")) false
      else lang match {
        case "python" =>
          (c.name == "__iter__" || c.name == "__next__") && (r.name.matches("tmp\\d+") || (c.astParent match {
            case a: Call if isOp(a) && isAssign(a) && arg(a, 2).exists(_.id == c.id) =>
              arg(a, 1).exists { case t: Identifier => t.name.matches("tmp\\d+"); case _ => false }
            case _ => false
          }))
        case "javascript" => c.name == "next" && r.name.matches("_iterator_\\d+")
        case _ => false
      }
    }
  }

  // the arguments a lowering block adds to its temp (`tmpN.append(x)` of a comprehension/generator, `tmpN.update(spread)` of a dict
  // literal): the block's value depends on them, so they are defs (defsOf) and use positions (usePositions) of the whole block
  def tmpMutArgs(b: Block): List[Expression] = kids(b).collect { case x: Expression => x }.lastOption match {
    case Some(t: Identifier) if t.name.matches("_?tmp_?\\d+") =>
      ownWalk(b).collect { case c: Call if isCallSite(c) && Set("append", "add", "update").contains(c.name) &&
        c.argument.l.exists(a => a.argumentIndex == 0 && a.isInstanceOf[Identifier] && a.asInstanceOf[Identifier].name == t.name) => c }
        .toList.flatMap(c => c.argument.l.filter(_.argumentIndex == 1))
    case _ => Nil
  }

  type Def = (AstNode, String, List[String]) // def node (Call | MethodParameterIn), head, fields
  // the projection is intraprocedural (spec §5.10): a def must belong to the method being projected
  var curOwn: Set[Long] = Set.empty
  var curM: Long = -1L

  def defsOf(e: AstNode, fields: List[String], seen: mutable.Set[(Long, List[String])], depth: Int): List[Def] = {
    if (depth > 40 || !seen.add((e.id, fields))) return Nil
    e match {
      case c: Call if isCallSite(c) =>
        if (!curOwn.contains(c.id)) Nil
        else if (isSynthLowering(c))
          // R3 (-p1-ml.md §3.4's cond analogue is `controlledBy` below): a frontend-synthetic call is a transparent
          // intermediate. The call stays a def (the shipped records are kept; the normalizer drops an edge that touches a
          // non-point) and the walk also continues through its arguments, so the real source connects directly.
          (c, "r", fields) :: c.argument.l.sortBy(_.argumentIndex).flatMap(a => defsOf(a, fields, seen, depth + 1))
        else List((c, "r", fields))
      case c: Call if isOp(c) && opName(c) == "fieldAccess" =>
        (arg(c, 1), arg(c, 2)) match {
          case (Some(b), Some(f: FieldIdentifier)) => defsOf(b, f.canonicalName :: fields, seen, depth + 1)
          case _ => Nil
        }
      case c: Call if isOp(c) && opName(c) == "indexAccess" =>
        (arg(c, 1), arg(c, 2)) match {
          case (Some(b), Some(k)) =>
            litKey(k) match {
              case Some(key) => defsOf(b, key :: fields, seen, depth + 1)
              case None => defsOf(b, fields, seen, depth + 1)
            }
          case _ => Nil
        }
      case c: Call if isOp(c) && isAssign(c) => arg(c, 2).toList.flatMap(r => defsOf(r, fields, seen, depth + 1))
      case c: Call if isOp(c) =>
        c.argument.l.sortBy(_.argumentIndex).flatMap {
          case _: FieldIdentifier | _: Literal => Nil
          case a => defsOf(a, fields, seen, depth + 1)
        }
      case c: Call => Nil // decorator plumbing / unnamed
      case b: Block =>
        // what the block adds to its temp (see tmpMutArgs) is a def of the block's value too
        val added0: List[Def] = tmpMutArgs(b).flatMap(a => defsOf(a, fields, seen, depth + 1))
        // R2: the temp of a `new`-lowering block (`BLOCK { tmp = alloc; tmp.<init>(..) / <operator>.new(tmp, ..); tmp }`) is
        // defined by the constructor call that takes it as its receiver
        val ctor: List[Def] = kids(b).collect { case x: Expression => x }.lastOption match {
          case Some(t: Identifier) =>
            ownWalk(b).collect { case c: Call if (c.name == "<init>" || c.name == "<operator>.new") && isCallSite(c) && curOwn.contains(c.id) &&
              c.argument.l.exists(a => a.argumentIndex == 0 && a.isInstanceOf[Identifier] && a.asInstanceOf[Identifier].name == t.name) => (c: AstNode, "r", fields) }.toList
          case _ => Nil
        }
        val added: List[Def] = added0 ++ ctor
        val base: List[Def] = objFields(b, true) match {
          case Some(fs) =>
            val wild = fs.filter(_._1 == WILD).flatMap { case (_, v) => defsOf(v, fields, seen, depth + 1) }
            fields match {
              case h :: t => fs.filter(_._1 == h).flatMap { case (_, v) => defsOf(v, t, seen, depth + 1) } ++ wild
              case Nil => fs.filter(_._1 != WILD).flatMap { case (_, v) => defsOf(v, Nil, seen, depth + 1) } ++ wild
            }
          case None =>
            kids(b).collect { case x: Expression => x }.lastOption.toList.flatMap(l => defsOf(l, fields, seen, depth + 1))
        }
        base ++ added
      case i: Identifier =>
        i._reachingDefIn.l.flatMap {
          case p: MethodParameterIn => if (p.astParent.id == curM) List((p: AstNode, "p" + p.index, fields)) else Nil
          case s: Identifier if s.id != i.id && s.name == i.name && curOwn.contains(s.id) =>
            s.astParent match {
              case a: Call if isOp(a) && isAssign(a) && arg(a, 1).exists(_.id == s.id) =>
                arg(a, 2).toList.flatMap(r => defsOf(r, fields, seen, depth + 1))
              // R2: the receiver of an `<init>` call is defined by that call (the constructor result)
              case ic: Call if ic.name == "<init>" && isCallSite(ic) && curOwn.contains(ic.id) && arg(ic, 0).exists(_.id == s.id) =>
                List((ic, "r", fields))
              // R1: an earlier same-name identifier that is not an assignment target: REACHING_DEF runs from one use to the
              // next, so the definition is whatever reaches that earlier use (`seen` bounds loops)
              case _ => defsOf(s, fields, seen, depth + 1)
            }
          case _ => Nil
        }
      case _ => Nil
    }
  }

  // use positions of an expression: flatten object literals into fields (cap 3 fields after the head). `ext = false` is the shipped
  // behaviour, used for the `args` of `cs` / `deco` facts (which stay equal to the slice's); `ext = true` is the data-projection
  // variant: a computed dict key and what a lowering block adds to its temp (`update(spread)`, `append`) are positions too.
  def usePositions(e: Expression, fields: List[String], ext: Boolean = false): List[(List[String], Expression)] = e match {
    case b: Block if fields.size < 3 =>
      objFields(b, ext) match {
        case Some(fs) if fs.nonEmpty =>
          fs.flatMap { case (k, v) => if (k == WILD) List((fields, v)) else usePositions(v, fields :+ k, ext) } ++
            (if (ext) tmpMutArgs(b).map(a => (fields, a: Expression)) else Nil)
        case _ => List((fields, e))
      }
    case _ => List((fields, e))
  }

  val histogram = mutable.Map[String, Int]()
  var methodsSeen = 0
  var projNs = 0L
  var cdgRaw = 0
  var cdgSelf = 0
  var cbRewritten = 0
  val cbRewrites = ArrayBuffer[ujson.Value]() // audit: [method, pk, pid, synthetic cond, [replacement conds]] (stats record)
  var dataRaw = 0

  val methods = cpg.method.isExternal(false).l.sortBy(m => (m.filename, line(m), col(m), m.id))
  methods.foreach { m =>
    methodsSeen += 1
    val ps = m.parameter.l.sortBy(_.index)
    emit(ujson.Obj("k" -> "m", "id" -> m.id, "name" -> m.name, "full" -> m.fullName, "file" -> m.filename,
      "l" -> line(m), "le" -> ip(m, "LINE_NUMBER_END"), "c" -> col(m),
      "pk" -> (m.astParent.label), "pid" -> m.astParent.id,
      "pfull" -> sp(m.astParent, "FULL_NAME"), "code" -> code(m).take(80)))
    ps.foreach { p =>
      emit(ujson.Obj("k" -> "p", "m" -> m.id, "i" -> p.index, "name" -> p.name, "l" -> line(p), "c" -> col(p), "code" -> code(p).take(80)))
    }

    val body: List[AstNode] = ownWalk(m.block).toList

    // decorators (Python): `name = deco(...)(METHOD_REF)` chains in this scope
    body.foreach {
      case a: Call if isOp(a) && isAssign(a) =>
        (arg(a, 1), arg(a, 2)) match {
          case (Some(t: Identifier), Some(rhs)) =>
            decoChain(rhs).foreach { case (chain, ref) =>
              if (lang == "python" && chain.nonEmpty) {
                chain.foreach { c =>
                  decoSkip += c.id
                  if (c.name.isEmpty) kids(c).collectFirst { case k: Call => k }.foreach(k => decoSkip += k.id)
                }
                chain.zipWithIndex.foreach { case (c, ordinal) =>
                  val expr: Option[Call] = if (c.name.isEmpty) kids(c).collectFirst { case k: Call => k } else Some(c)
                  expr.foreach { dc =>
                    val args = dc.argument.l.filter(isPos).sortBy(a => (a.argumentIndex, a.id)).flatMap { a2 =>
                      // a decorator's own receiver is argument 0; positional args are a0.. ; kwargs carry argumentName
                      usePositions(a2, Nil).map { case (fs, ee) =>
                        ujson.Obj("i" -> a2.argumentIndex, "an" -> a2.argumentName.getOrElse(""), "f" -> ujson.Arr.from(fs), "e" -> ex(ee, 0))
                      }
                    }
                    emit(ujson.Obj("k" -> "deco", "m" -> m.id, "target" -> ref.methodFullName, "o" -> ordinal,
                      "name" -> dc.name, "code" -> code(dc).take(160), "l" -> line(dc), "c" -> col(dc),
                      "recv" -> ex(dc.argument.l.find(_.argumentIndex == 0).getOrElse(dc), 0),
                      "args" -> ujson.Arr.from(args)))
                  }
                }
              }
            }
          case _ =>
        }
      case _ =>
    }

    curM = m.id
    curFull = m.fullName
    curOwn = body.map(_.id).toSet
    val callSites = body.collect { case c: Call if isCallSite(c) => c }
    // environment reads by subscript: call sites with their own data records, neither defs (`defsOf` still walks through them)
    // nor controlledBy points
    val envReads = body.collect { case c: Call if isEnvRead(c) => c }
    val returns = body.collect { case r: Return => r }
    val csIds = callSites.map(_.id).toSet
    val retIds = returns.map(_.id).toSet

    // conditions = CDG sources among this method's CFG nodes (the CDG decides what counts, spec §5.5)
    val cdgSources = m.cfgNode.l.filter(n => n._cdgOut.nonEmpty && !n.isInstanceOf[Method] && !n.isInstanceOf[MethodReturn])
    val condIds = cdgSources.map(_.id).toSet
    cdgSources.foreach { n =>
      emit(ujson.Obj("k" -> "c", "m" -> m.id, "id" -> n.id, "l" -> line(n), "c" -> col(n), "code" -> code(n).take(400), "lab" -> n.label))
    }

    returns.foreach { r =>
      emit(ujson.Obj("k" -> "r", "m" -> m.id, "id" -> r.id, "l" -> line(r), "c" -> col(r)))
    }

    envReads.foreach { c =>
      val key = arg(c, 2).toList.flatMap(k => usePositions(k, Nil).map { case (fs, ee) =>
        ujson.Obj("i" -> 1, "an" -> "", "f" -> ujson.Arr.from(fs), "e" -> ex(ee, 0))
      })
      emit(ujson.Obj("k" -> "cs", "m" -> m.id, "id" -> c.id, "name" -> c.name, "mfn" -> ENV_GETITEM,
        "l" -> line(c), "c" -> col(c), "code" -> code(c).take(2000), "dt" -> c.dispatchType,
        "in" -> ujson.Arr(), "out" -> ujson.Arr(ENV_GETITEM), "args" -> ujson.Arr.from(key)))
    }

    callSites.foreach { c =>
      val callees = c.callee.l
      val inRepo = callees.filter(x => !x.isExternal)
      val outRepo = callees.filter(_.isExternal).map(_.fullName).distinct.sorted
      val args = c.argument.l.filter(a => isArg(a) && !isArtifactRef(a)).sortBy(a => (a.argumentIndex, a.id)).flatMap { a =>
        usePositions(a, Nil).map { case (fs, ee) =>
          ujson.Obj("i" -> a.argumentIndex, "an" -> a.argumentName.getOrElse(""), "f" -> ujson.Arr.from(fs), "e" -> ex(ee, 0))
        }
      }
      val csFact = ujson.Obj("k" -> "cs", "m" -> m.id, "id" -> c.id, "name" -> c.name, "mfn" -> c.methodFullName,
        "l" -> line(c), "c" -> col(c), "code" -> code(c).take(2000), "dt" -> c.dispatchType,
        "in" -> ujson.Arr.from(inRepo.sortBy(_.id).map(x => ujson.Obj("id" -> x.id, "full" -> x.fullName))),
        "out" -> ujson.Arr.from(outRepo), "args" -> ujson.Arr.from(args))
      recvTag(c).foreach(t => csFact("rt") = t)
      emit(csFact)
    }

    // module / type level constants: direct block children `NAME = <rhs>`
    if (m.name == "<module>" || m.name == ":program" || m.name == "<body>") {
      // jssrc2cpg writes `export const X = v` as a BLOCK child of `:program` holding `const X = v` and `exports.X = X` (5d): the
      // assignment children of such a block are module constants too (the `exports.X` one has no Identifier target and is skipped)
      val exported: List[Call] =
        if (lang != "javascript") Nil
        else kids(m.block).collect { case b: Block if code(b).startsWith("export") => b }
          .flatMap(b => kids(b).collect { case a: Call if isOp(a) && isAssign(a) => a })
      val tops = kids(m.block).collect { case a: Call if isOp(a) && isAssign(a) => a } ++ exported
      tops.foreach { a =>
        (arg(a, 1), arg(a, 2)) match {
          // an annotated class variable, `X: str = v`, is a plain assignment of `<body>`: marked, so that it reads as a class constant
          case (Some(t: Identifier), Some(rhs)) if lang == "python" && m.name == "<body>" && decoChain(rhs).isEmpty && !t.name.startsWith("tmp") =>
            emit(ujson.Obj("k" -> "const", "m" -> m.id, "name" -> t.name, "l" -> line(a), "e" -> ex(rhs, 0), "via" -> "body"))
          case (Some(t: Identifier), Some(rhs)) if decoChain(rhs).isEmpty && !t.name.startsWith("tmp") && !t.name.startsWith("_tmp_") =>
            emit(ujson.Obj("k" -> "const", "m" -> m.id, "name" -> t.name, "l" -> line(a), "e" -> ex(rhs, 0)))
          case _ =>
        }
      }
      // python class body: each `X = v` is lowered to `BLOCK { X = v; cls.X = X }`; `via` marks the constant as a class one
      if (lang == "python" && m.name == "<body>") kids(m.block).collect { case b: Block => b }.foreach { b =>
        kids(b) match {
          case List(a: Call, k: Call) if isOp(a) && isAssign(a) && isOp(k) && isAssign(k) =>
            (arg(a, 1), arg(a, 2), arg(k, 1)) match {
              case (Some(t: Identifier), Some(rhs), Some(f: Call)) if opName(f) == "fieldAccess" && arg(f, 2).flatMap(fieldOf).contains(t.name) &&
                arg(f, 1).exists { case i: Identifier => i.name == "cls"; case _ => false } && decoChain(rhs).isEmpty =>
                emit(ujson.Obj("k" -> "const", "m" -> m.id, "name" -> t.name, "l" -> line(a), "e" -> ex(rhs, 0), "via" -> "class"))
              case _ =>
            }
          case _ =>
        }
      }
    }

    // ---- projection: data ----
    def isCompIterator(n: AstNode): Boolean = {
      if (code(n) != "iteratorNonEmptyOrException") return false
      n.astParent match {
        case w: ControlStructure if w.controlStructureType == "WHILE" =>
          var cur: AstNode = w.astParent
          while (cur != null && cur.isInstanceOf[Block]) cur = cur.astParent
          cur.isInstanceOf[Call]
        case _ => false
      }
    }
    val t0 = System.nanoTime
    def emitData(useKind: String, useId: Long, toHead: String, toFields: List[String], expr: AstNode): Unit = {
      val seen = mutable.Set[(Long, List[String])]()
      defsOf(expr, Nil, seen, 0).foreach { case (dn, head, fs) =>
        dataRaw += 1
        val defObj = dn match {
          case c: Call => ujson.Obj("dk" -> "cs", "did" -> c.id)
          case p: MethodParameterIn => ujson.Obj("dk" -> "p", "did" -> m.id, "di" -> p.index)
          case _ => ujson.Obj("dk" -> "?", "did" -> dn.id)
        }
        val o = ujson.Obj("k" -> "d", "m" -> m.id, "uk" -> useKind, "uid" -> useId, "th" -> toHead,
          "tf" -> ujson.Arr.from(toFields), "h" -> head, "ff" -> ujson.Arr.from(fs))
        defObj.obj.foreach { case (k, v) => o(k) = v }
        emit(o)
      }
    }
    // ---- the name argument of an environment read ----
    // A name put together here (`p + n`, f-string, `%`, `k += x`) is not the caller's text, although the projection is transparent
    // to operators: such an argument gets no data record, so it stays unreadable (`env:unresolved`) and is not lifted.
    val assignments: Map[String, List[Call]] = body.collect { case a: Call if isOp(a) && isAssign(a) => a }
      .groupBy(a => arg(a, 1) match { case Some(t: Identifier) => t.name; case _ => "" })
    def builtText(e: Expression, seen: Set[String]): Boolean = e match {
      case i: Identifier => !seen(i.name) && assignments.getOrElse(i.name, Nil).exists(a =>
        a.name != "<operator>.assignment" || arg(a, 2).exists(r => builtText(r, seen + i.name)))
      case c: Call if isOp(c) => Set("addition", "formatString", "modulo").contains(opName(c))
      case _ => false
    }
    val ENV_CALL = "os\\.py:<module>\\.(getenv|(environ|<member>\\(environ\\))\\.(get|pop|setdefault))"
    def isEnvName(c: Call, a: Expression): Boolean = lang == "python" && c.methodFullName.matches(ENV_CALL) &&
      (a.argumentName.contains("key") || (a.argumentIndex == 1 && !a.argumentName.exists(_.nonEmpty)))

    envReads.foreach { c =>
      arg(c, 2).filterNot(k => builtText(k, Set.empty)).foreach {
        // Joern's data flow gives the key of a subscript no reaching definition. The one case restored here is the pass-through: a
        // parameter the method never assigns. Any other variable key stays unreadable.
        case i: Identifier if !assignments.contains(i.name) => ps.find(p => i._refOut.l.exists(_.id == p.id)).foreach { p =>
          dataRaw += 1
          emit(ujson.Obj("k" -> "d", "m" -> m.id, "uk" -> "cs", "uid" -> c.id, "th" -> "a0", "tf" -> ujson.Arr(),
            "h" -> ("p" + p.index), "ff" -> ujson.Arr(), "dk" -> "p", "did" -> m.id, "di" -> p.index))
        }
        case k => usePositions(k, Nil, true).foreach { case (fs, ee) => emitData("cs", c.id, "a0", fs, ee) }
      }
    }
    callSites.foreach { c =>
      c.argument.l.filter(isArg).sortBy(a => (a.argumentIndex, a.id)).foreach { a =>
        val head = if (a.argumentName.exists(_.nonEmpty)) "kw." + a.argumentName.get else if (a.argumentIndex == 0) "recv" else "a" + (a.argumentIndex - 1)
        usePositions(a, Nil, true).filterNot(_ => isEnvName(c, a) && builtText(a, Set.empty))
          .foreach { case (fs, ee) => emitData("cs", c.id, head, fs, ee) }
      }
    }
    returns.foreach { r =>
      kids(r).collect { case e: Expression => e }.headOption.foreach { e =>
        usePositions(e, Nil, true).foreach { case (fs, ee) => emitData("r", r.id, "ret", fs, ee) }
      }
    }
    cdgSources.foreach { n => emitData("c", n.id, "", Nil, n) }
    // the `for` STATEMENT's header cond (`iteratorNonEmptyOrException`, a WHILE lowering outside any expression) is the condition
    // point of `for <target> in <iterable>`: what defines the iterable flows into it (`tmp = <iterable>.__iter__()` heads the lowering)
    if (lang == "python") cdgSources.foreach { n =>
      if (code(n) == "iteratorNonEmptyOrException" && !isCompIterator(n)) {
        n.astParent match {
          case w: ControlStructure if w.controlStructureType == "WHILE" =>
            // the iterator call heads the lowering block: `tmp1 = x.__iter__()`, `tmp1 = BLOCK { tmp2 = x; tmp2.__iter__() }` or a statement
            def iterCall(e: AstNode): Option[Call] = e match {
              case c: Call if c.name == "__iter__" => Some(c)
              case c: Call if isOp(c) && isAssign(c) => arg(c, 2).flatMap(iterCall)
              case blk: Block => kids(blk).collect { case x: Expression => x }.lastOption.flatMap(iterCall)
              case _ => None
            }
            kids(w.astParent).filterNot(_.isInstanceOf[ControlStructure]).flatMap(iterCall).flatMap(ic => arg(ic, 0))
              .foreach(recv => emitData("c", n.id, "", Nil, recv))
          case _ =>
        }
      }
    }

    // ---- projection: controlledBy (CDG, raw) ----
    def pointOf(t: AstNode): Option[(String, Long)] = {
      var cur: AstNode = t
      while (cur != null) {
        cur match {
          case x if condIds.contains(x.id) => return Some(("c", x.id))
          case c: Call if csIds.contains(c.id) => return Some(("cs", c.id))
          case r: Return if retIds.contains(r.id) => return Some(("r", r.id))
          case _: Method => return None
          case _ =>
        }
        cur = cur.astParent
      }
      None
    }
    // 4b, synthetic-cond transparency (-p1-ml.md §3.4). A cond is frontend-synthetic when it is (python only; the list is closed):
    //  - a `try`-lowering cond: a CDG source that is a statement lying directly in a try body (not the condition of an if / while /
    //    for / match, not a ternary or short-circuit operand): Joern prints it as the statement's code (`open_ = keep_going()`);
    //  - a generator / comprehension iterator: `iteratorNonEmptyOrException` whose lowering sits in an expression (a call's
    //    argument or an assignment's value). The `for`-STATEMENT iterator carries the same code and is NOT synthetic.
    def isTryLowering(n: AstNode): Boolean = {
      var cur: AstNode = n
      while (cur != null && !cur.isInstanceOf[Block]) {
        cur.astParent match {
          case _: ControlStructure => return false
          case c: Call if isOp(c) && Set("logicalAnd", "logicalOr", "logicalNot", "conditional").contains(opName(c)) => return false
          case _ =>
        }
        cur = cur.astParent
      }
      cur match {
        case b: Block => b.order == 1 && (b.astParent match { case cs: ControlStructure => cs.controlStructureType == "TRY"; case _ => false })
        case _ => false
      }
    }
    val synthCond: Set[Long] =
      if (lang == "python") cdgSources.filter(n => isTryLowering(n) || isCompIterator(n)).map(_.id).toSet else Set.empty

    val cbEdges = ArrayBuffer[(String, Long, Long)]() // (point kind, point id, cond id), raw
    cdgSources.foreach { k =>
      k._cdgOut.l.foreach { tgt =>
        tgt match {
          case ta: AstNode =>
            pointOf(ta).foreach { case (pk, pid) =>
              cdgRaw += 1
              if (pk == "c" && pid == k.id) cdgSelf += 1
              cbEdges += ((pk, pid, k.id))
              // a call that is itself a CDG source is both a cond point and a call point; `pointOf` returns the cond, so the
              // call point gets its own edge (never for the self-edge: a call is not controlled by its own cond)
              if (pk == "c" && pid != k.id && csIds.contains(pid)) cbEdges += (("cs", pid, k.id))
            }
          case _ =>
        }
      }
    }
    val ctrlOf = cbEdges.filter(_._1 == "c").groupBy(_._2).map { case (pid, es) => pid -> es.map(_._3).filter(_ != pid).distinct.toList.sorted }
    // the nearest non-synthetic conds above a synthetic cond (one per governing real cond; none = ungoverned)
    def nearestReal(s: Long, visited: Set[Long]): List[Long] =
      ctrlOf.getOrElse(s, Nil).filterNot(visited.contains).flatMap { c =>
        if (synthCond.contains(c)) nearestReal(c, visited + c) else List(c)
      }.distinct.sorted
    val emitted = mutable.Set[(String, Long, Long)]() // replacement edges only: raw edges (repeats included) are kept as shipped
    cbEdges.foreach { case (pk, pid, cond) =>
      val selfEdge = pk == "c" && pid == cond
      if (selfEdge || !synthCond.contains(cond)) emit(ujson.Obj("k" -> "cb", "m" -> m.id, "pk" -> pk, "pid" -> pid, "cond" -> cond))
      else {
        val ends = nearestReal(cond, Set(cond))
        cbRewritten += 1
        cbRewrites += ujson.Arr(m.id, pk, pid, cond, ujson.Arr.from(ends))
        ends.foreach { c2 => if (emitted.add((pk, pid, c2))) emit(ujson.Obj("k" -> "cb", "m" -> m.id, "pk" -> pk, "pid" -> pid, "cond" -> c2)) }
      }
    }
    val dt = System.nanoTime - t0
    projNs += dt
    val bucket = if (dt < 1000000L) "<1ms" else if (dt < 10000000L) "1-10ms" else if (dt < 100000000L) "10-100ms" else if (dt < 1000000000L) "100ms-1s" else ">=1s"
    histogram(bucket) = histogram.getOrElse(bucket, 0) + 1
  }

  // type declarations (structure only; normalize.py decides which are symbols)
  cpg.typeDecl.isExternal(false).l.sortBy(t => (t.filename, line(t), col(t), t.id)).foreach { t =>
    emit(ujson.Obj("k" -> "t", "id" -> t.id, "name" -> t.name, "full" -> t.fullName, "file" -> t.filename,
      "l" -> line(t), "c" -> col(t), "pk" -> t.astParent.label, "pid" -> t.astParent.id, "pfull" -> sp(t.astParent, "FULL_NAME")))
  }
  // files the frontend parsed (the per-file rule's denominator is measured by cpg-content-check.sc)
  cpg.file.l.sortBy(_.name).foreach { f => emit(ujson.Obj("k" -> "f", "name" -> f.name)) }

  val tEnd = System.nanoTime
  emit(ujson.Obj("k" -> "stats", "loadMs" -> ((tLoaded - tStart) / 1000000L), "projectionMs" -> (projNs / 1000000L),
    "totalMs" -> ((tEnd - tStart) / 1000000L), "methods" -> methodsSeen, "cdgRaw" -> cdgRaw, "cdgSelf" -> cdgSelf,
    "dataRaw" -> dataRaw, "cbRewritten" -> cbRewritten, "cbRewrites" -> ujson.Arr.from(cbRewrites), "histogram" -> ujson.Obj.from(histogram.toList.sortBy(_._1).map { case (k, v) => k -> ujson.Num(v) })))
  w.close()
  println(s"EXTRACT lang=$lang methods=$methodsSeen cdgRaw=$cdgRaw cdgSelf=$cdgSelf dataRaw=$dataRaw projectionMs=${projNs / 1000000L}")
}
