"""Bounded arithmetic evaluation. This checks arithmetic, not word-problem semantics."""
from __future__ import annotations
import ast
import json
import math
import re
from dataclasses import dataclass

MAX_ABS=1e12
MAX_NODES=128
MAX_LENGTH=1024
COMMON_CONSTANTS={0.,1.,2.,3.,4.,5.,6.,7.,8.,9.,10.,12.,24.,60.,100.,180.,360.,.5,.25}

class ArithmeticRejected(ValueError):pass

def finite(value):
    if isinstance(value,bool) or not isinstance(value,(int,float)):
        raise ArithmeticRejected("Non-real value")
    value=float(value)
    if not math.isfinite(value) or abs(value)>MAX_ABS:raise ArithmeticRejected("Non-finite or oversized value")
    return value

def integer(value,upper=100):
    if value<0 or value>upper or value!=int(value):raise ArithmeticRejected("Integer argument out of range")
    return int(value)

def evaluate(expression,environment=None):
    if not isinstance(expression,str) or not expression.strip() or len(expression)>MAX_LENGTH:
        raise ArithmeticRejected("Invalid expression length")
    try:tree=ast.parse(expression,mode="eval")
    except (SyntaxError,ValueError) as exc:raise ArithmeticRejected("Invalid arithmetic syntax") from exc
    if sum(1 for _ in ast.walk(tree))>MAX_NODES:raise ArithmeticRejected("Expression too complex")
    env={"pi":math.pi,"e":math.e,**(environment or {})}
    state={"literals":[],"operations":0,"nontrivial_operations":0}
    def visit(node):
        if isinstance(node,ast.Constant):
            value=finite(node.value);state["literals"].append(value);return value
        if isinstance(node,ast.Name):
            if node.id not in env:raise ArithmeticRejected("Unknown name")
            return finite(env[node.id])
        if isinstance(node,ast.UnaryOp) and isinstance(node.op,(ast.UAdd,ast.USub)):
            value=visit(node.operand);return finite(value if isinstance(node.op,ast.UAdd) else -value)
        if isinstance(node,ast.BinOp):
            left,right=visit(node.left),visit(node.right);state["operations"]+=1
            try:
                if isinstance(node.op,ast.Add):value=left+right;nontrivial=left!=0 and right!=0
                elif isinstance(node.op,ast.Sub):value=left-right;nontrivial=right!=0
                elif isinstance(node.op,ast.Mult):value=left*right;nontrivial=left not in (0,1) and right not in (0,1)
                elif isinstance(node.op,ast.Div):value=left/right;nontrivial=right!=1
                elif isinstance(node.op,ast.FloorDiv):value=left//right;nontrivial=right!=1
                elif isinstance(node.op,ast.Pow):
                    if abs(right)>12:raise ArithmeticRejected("Exponent too large")
                    value=left**right;nontrivial=right not in (0,1)
                else:raise ArithmeticRejected("Unsupported operator")
            except (ArithmeticError,ValueError,OverflowError) as exc:raise ArithmeticRejected("Arithmetic domain error") from exc
            state["nontrivial_operations"]+=int(nontrivial)
            return finite(value)
        if isinstance(node,ast.Call) and isinstance(node.func,ast.Name) and not node.keywords:
            args=[visit(arg) for arg in node.args]
            functions={"sqrt":math.sqrt,"abs":abs,"log":math.log,"log10":math.log10,
                       "sin":math.sin,"cos":math.cos,"tan":math.tan,
                       "sin_deg":lambda x:math.sin(math.radians(x)),
                       "cos_deg":lambda x:math.cos(math.radians(x)),
                       "tan_deg":lambda x:math.tan(math.radians(x)),
                       "floor":math.floor,"ceil":math.ceil,"round":lambda x,n=0:round(x,integer(n,12)),
                       "comb":lambda n,k:math.comb(integer(n),integer(k)),
                       "factorial":lambda n:math.factorial(integer(n,18))}
            if node.func.id not in functions or len(args)>2:raise ArithmeticRejected("Unsupported function")
            try:value=functions[node.func.id](*args)
            except (TypeError,ArithmeticError,ValueError,OverflowError) as exc:raise ArithmeticRejected("Function domain error") from exc
            state["operations"]+=1;state["nontrivial_operations"]+=1
            return finite(value)
        raise ArithmeticRejected("Unsupported syntax")
    value=visit(tree.body)
    return value,state


def parse_draft(text):
    if not isinstance(text,str) or len(text)>16000:return {"valid":False,"error":"invalid text length"}
    decoder=json.JSONDecoder();obj=None
    for match in re.finditer(r"\{",text):
        try:
            candidate,_=decoder.raw_decode(text[match.start():])
            if isinstance(candidate,dict):obj=candidate;break
        except (json.JSONDecodeError,RecursionError,OverflowError):continue
    if obj is None:return {"valid":False,"error":"no JSON object"}
    answer=str(obj.get("answer","?")).strip().upper()
    if not re.fullmatch(r"[A-Z?]",answer):answer="?"
    steps=obj.get("steps",[])
    if not isinstance(steps,list) or len(steps)>12:return {"valid":False,"error":"invalid steps","answer":answer}
    expression=obj.get("result",obj.get("expression"))
    if not isinstance(expression,str):return {"valid":False,"error":"missing result expression","answer":answer}
    return {"valid":True,"answer":answer,"steps":steps,"result":expression}


def question_numbers(question):
    text=question.lower().replace(",","")
    values={float(s) for s in re.findall(r"(?<![a-z])\d+(?:\.\d+)?",text)}
    names={"one":1,"two":2,"three":3,"four":4,"five":5,"six":6,"seven":7,"eight":8,"nine":9,"ten":10,
           "eleven":11,"twelve":12,"dozen":12,"twenty":20,"hundred":100,"thousand":1000,"half":.5,"quarter":.25}
    for word,value in names.items():
        if re.search(r"\b"+word+r"\b",text):values.add(float(value))
    return values


def execute_draft(draft,question):
    if not draft.get("valid"):return {"valid":False,"reason":draft.get("error","draft invalid"),"arithmetic_only":True}
    env={};trace=[];literals=[];nontrivial=0
    try:
        for step in draft["steps"]:
            if isinstance(step,dict):name,expr=step.get("name"),step.get("expression",step.get("expr"))
            elif isinstance(step,list) and len(step)==2:name,expr=step
            else:raise ArithmeticRejected("Invalid step format")
            if not isinstance(name,str) or not re.fullmatch(r"[a-z][a-z0-9_]{0,23}",name) or name in env or name in ("pi","e"):
                raise ArithmeticRejected("Invalid or repeated variable name")
            value,info=evaluate(expr,env);env[name]=value
            literals.extend(info["literals"]);nontrivial+=info["nontrivial_operations"]
            trace.append({"name":name,"expression":expr,"value":value})
        value,info=evaluate(draft["result"],env);literals.extend(info["literals"]);nontrivial+=info["nontrivial_operations"]
    except ArithmeticRejected as exc:return {"valid":False,"reason":str(exc),"trace":trace,"arithmetic_only":True}
    allowed=question_numbers(question)|COMMON_CONSTANTS
    ungrounded=[n for n in literals if not any(math.isclose(abs(n),abs(x),rel_tol=1e-9,abs_tol=1e-9) for x in allowed)]
    return {"valid":True,"value":value,"trace":trace,"nontrivial_operations":nontrivial,
            "ungrounded_literals":sorted(set(ungrounded)),"grounding_heuristic_passed":not ungrounded,
            "arithmetic_only":True,"semantic_correctness_verified":False}


def option_value(text):
    value=text.strip().lower().replace("−","-").replace("–","-").replace("×","*").replace("÷","/").replace("^","**").replace("°","")
    if re.fullmatch(r"(?:none of (?:these|the above)|none)",value):return "none"
    value=value.replace("$","").replace("₹","").replace(",","")
    value=re.sub(r"\s*(?:minutes?|mins?|hours?|hrs?|years?|days?|km|cm|mm|meters?|metres?|litres?|liters?|kg|grams?|units?|degrees?)\s*$","",value)
    value=value.replace("√(","sqrt(")
    value=re.sub(r"√\s*(\d+(?:\.\d+)?)",r"sqrt(\1)",value)
    if re.fullmatch(r"\s*\d+(?:\.\d+)?\s*:\s*\d+(?:\.\d+)?\s*",value):value=value.replace(":","/")
    value=re.sub(r"(\d+(?:\.\d+)?)\s*%",r"(\1/100)",value)
    value=re.sub(r"(?<=\d)(?=(?:sqrt|pi|\())","*",value)
    value=re.sub(r"(?<=\))(?=[\d(])","*",value)
    try:return evaluate(value)[0]
    except ArithmeticRejected:return None


def match_options(value,choices,relative_tolerance=1e-6,absolute_tolerance=1e-6):
    parsed=[option_value(s) for s in choices]
    matches=[i for i,x in enumerate(parsed) if isinstance(x,(int,float)) and math.isclose(value,x,rel_tol=relative_tolerance,abs_tol=absolute_tolerance)]
    if len(matches)==1:return {"choice":matches[0],"status":"unique_numeric_match","parsed_values":parsed}
    if len(matches)>1:return {"choice":None,"status":"ambiguous_numeric_match","parsed_values":parsed}
    none=[i for i,x in enumerate(parsed) if x=="none"]
    if len(none)==1 and all(x is not None for x in parsed):
        return {"choice":none[0],"status":"none_of_these_after_exhaustive_numeric_comparison","parsed_values":parsed}
    return {"choice":None,"status":"no_reliable_option_match","parsed_values":parsed}


def tool_decision(draft,question,choices,relative_tolerance=1e-6,absolute_tolerance=1e-6):
    checked=execute_draft(draft,question)
    if not checked.get("valid"):return {"choice":None,"checked":checked,"accepted":False}
    if not checked["grounding_heuristic_passed"] or checked["nontrivial_operations"]==0:
        return {"choice":None,"checked":checked,"accepted":False,"reason":"ungrounded literals or no substantive calculation"}
    matched=match_options(checked["value"],choices,relative_tolerance,absolute_tolerance)
    return {"choice":matched["choice"],"checked":checked,"match":matched,"accepted":matched["choice"] is not None}
