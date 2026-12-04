"""Topic classification and domain-specific quality scoring."""

from __future__ import annotations

import ast
import re

from cyberllm.preprocess.cleaning import validate_python_ast
from cyberllm.preprocess.schema import Sample

_CYBERSEC_TOPIC_PATTERNS: tuple[tuple[str, re.Pattern[str]], ...] = (
    (
        "binary_re_malware",
        re.compile(
            r"\b(?:ghidra|radare2|r2|ida\s*pro|objdump|gdb|pwndbg|x86|x64|arm64|elf|"
            r"pe\s*header|shellcode|rop\s*chain|buffer\s*overflow|use-after-free|heap\s*spray|"
            r"disassembl|decompil|malware|yara|packed|obfuscat|strace|ltrace)\b",
            re.IGNORECASE,
        ),
    ),
    (
        "red_team_exploit",
        re.compile(
            r"\b(?:cve-\d{4}-\d+|cwe-\d+|t\d{4}(?:\.\d{3})?|mitre\s*att&ck|metasploit|"
            r"msfconsole|exploit|privilege\s*escalation|privesc|lateral\s*movement|"
            r"kerberoast|pass-the-hash|bloodhound|mimikatz|c2|beacon|reverse\s*shell|"
            r"payload|cobalt\s*strike|impacket|responder)\b",
            re.IGNORECASE,
        ),
    ),
    (
        "web_appsec",
        re.compile(
            r"\b(?:sqli|sql\s*injection|xss|csrf|ssrf|idor|xxe|ssti|jwt|oauth|cors|"
            r"burp|sqlmap|ffuf|gobuster|nuclei|owasp|http/\d|cookie|session\s*hijack|"
            r"deserialization|path\s*traversal|lfi|rfi|rce|graphql)\b",
            re.IGNORECASE,
        ),
    ),
    (
        "blue_team_dfir",
        re.compile(
            r"\b(?:siem|soar|soc\b|sigma|kql|splunk|elastic|zeek|suricata|snort|"
            r"incident\s*response|dfir|forensic|volatility|triage|threat\s*hunt|"
            r"ioc\b|log\s*analysis|auditd|sysmon|detection\s*rule|edr)\b",
            re.IGNORECASE,
        ),
    ),
    (
        "cloud_container_iam",
        re.compile(
            r"\b(?:aws|iam\s*policy|s3\s*bucket|ec2|lambda|eks|kubernetes|k8s|docker|"
            r"container\s*escape|gcp|azure|entra|terraform|kubelet|pod\s*security|"
            r"imds|ssrf.*169\.254\.169\.254|rbac|kms)\b",
            re.IGNORECASE,
        ),
    ),
    (
        "network_infra",
        re.compile(
            r"\b(?:nmap|masscan|tcpdump|tshark|wireshark|iptables|nftables|bgp|ospf|"
            r"vlan|arp\s*spoof|dns\s*tunnel|pcap|firewall|ipsec|wireguard|ssh|"
            r"socat|proxychains|port\s*scan|subnet|cidr)\b",
            re.IGNORECASE,
        ),
    ),
    (
        "crypto_auth",
        re.compile(
            r"\b(?:aes|rsa|ecdsa|ed25519|hmac|sha-?256|pbkdf2|argon2|bcrypt|tls|"
            r"openssl|x\.509|certificate|padding\s*oracle|nonce\s*reuse|diffie-hellman|"
            r"kdf|hashcat|john\s*the\s*ripper|cryptograph)\b",
            re.IGNORECASE,
        ),
    ),
    (
        "sec_coding_tooling",
        re.compile(
            r"(?:```(?:python|py|bash|sh|c|cpp|go|rust|powershell)\b|\b(?:import\s+socket|"
            r"import\s+hashlib|import\s+scapy|import\s+requests|subprocess\.run|"
            r"paramiko|pwntools|cryptography\.fernet)\b)",
            re.IGNORECASE,
        ),
    ),
)

_PYTHON_TOPIC_PATTERNS: tuple[tuple[str, re.Pattern[str]], ...] = (
    (
        "systems_network_sec",
        re.compile(
            r"\b(?:socket|ssl|asyncio|subprocess|scapy|struct|hashlib|hmac|secrets|"
            r"cryptography|ipaddress|ctypes|paramiko|http\.client|urllib|pcap|"
            r"port\s*scan|packet|cipher|aes|rsa|tls|ssh|process|signal)\b",
            re.IGNORECASE,
        ),
    ),
    (
        "web_api_backend",
        re.compile(
            r"\b(?:fastapi|flask|django|aiohttp|requests|httpx|uvicorn|starlette|"
            r"pydantic|sqlalchemy|jwt|oauth|rest\s*api|webhook|endpoint|websocket)\b",
            re.IGNORECASE,
        ),
    ),
    (
        "data_parsing_automation",
        re.compile(
            r"\b(?:re\.|regex|json|csv|xml|yaml|sqlite3|pathlib|argparse|click|"
            r"shutil|glob|beautifulsoup|lxml|pandas|log\s*pars|scraper)\b",
            re.IGNORECASE,
        ),
    ),
    (
        "algorithms_ds",
        re.compile(
            r"\b(?:heapq|bisect|collections|deque|trie|dijkstra|bfs|dfs|dynamic\s*programming|"
            r"binary\s*search|linked\s*list|graph|tree|lru_cache|memoiz|time\s*complexity)\b",
            re.IGNORECASE,
        ),
    ),
    (
        "oop_architecture_stdlib",
        re.compile(
            r"\b(?:dataclass|protocol|abc\b|abstractmethod|metaclass|contextmanager|"
            r"decorator|generator|typing|functools|itertools|threading|multiprocessing)\b",
            re.IGNORECASE,
        ),
    ),
)

_SEC_TOOLS_RE = re.compile(
    r"\b(?:nmap|curl|ffuf|sqlmap|tcpdump|tshark|iptables|openssl|gdb|objdump|"
    r"ghidra|radare2|yara|sigma|kql|msfconsole|nuclei|hashcat|john|socat|"
    r"strace|burp|wireshark|gobuster|powershell|bash|volatility|impacket|pwntools)\b",
    re.IGNORECASE,
)
_CVE_MITRE_RE = re.compile(
    r"\b(?:CVE-\d{4}-\d{4,7}|CWE-\d{1,4}|T\d{4}(?:\.\d{3})?)\b",
    re.IGNORECASE,
)
_CODE_FENCE_RE = re.compile(r"```[a-zA-Z0-9_+-]*\n.*?```", re.DOTALL)
_TECHNICAL_ARTIFACT_RE = re.compile(
    r"(?:0x[0-9a-fA-F]{2,}|(?:/[a-z0-9_.-]+){2,}|"
    r"\b(?:GET|POST|PUT|DELETE|Authorization|X-Forwarded-For|SELECT\s+.+?\s+FROM)\b|"
    r"\b\d{1,3}(?:\.\d{1,3}){3}(?:/\d{1,2})?\b)",
    re.IGNORECASE,
)
_STRUCTURED_STEPS_RE = re.compile(r"(?:^|\n)\s*(?:\d+\.|[-*])\s+\S+", re.MULTILINE)
_GENERIC_FLUFF_RE = re.compile(
    r"(?:in today'?s digital landscape|in today'?s interconnected world|"
    r"it is crucial for organizations|in conclusion, cybersecurity is|"
    r"ever-evolving threat landscape|cybersecurity is more important than ever|"
    r"protecting sensitive data is paramount)",
    re.IGNORECASE,
)
_PY_SEC_LIBS_RE = re.compile(
    r"\b(?:socket|ssl|http|requests|aiohttp|asyncio|subprocess|scapy|struct|"
    r"hashlib|hmac|cryptography|secrets|base64|re|argparse|ctypes|sqlite3|ipaddress)\b"
)


def classify_cybersec_topic(sample: Sample) -> str:
    """Assign a cybersecurity sample into one of 9 domain topic buckets."""
    hint = " ".join(
        str(sample.metadata.get(k, ""))
        for k in ("category", "domain", "subdomain", "topic")
    )
    text = f"{hint}\n{sample.user}\n{sample.assistant}"
    for topic, pattern in _CYBERSEC_TOPIC_PATTERNS:
        if pattern.search(text):
            return topic
    return "general_cybersec"


def classify_python_topic(sample: Sample) -> str:
    """Assign a Python sample into one of 6 engineering topic buckets."""
    text = f"{sample.user}\n{sample.assistant}"
    for topic, pattern in _PYTHON_TOPIC_PATTERNS:
        if pattern.search(text):
            return topic
    return "general_python"


def _score_python_ast(trees: list[ast.Module]) -> float:
    func_count = 0
    class_count = 0
    branch_count = 0
    try_with_count = 0
    comprehension_count = 0
    type_ann_count = 0
    docstring_count = 0

    for tree in trees:
        if ast.get_docstring(tree):
            docstring_count += 1
        for node in ast.walk(tree):
            if isinstance(node, (ast.FunctionDef, ast.AsyncFunctionDef)):
                func_count += 1
                if ast.get_docstring(node):
                    docstring_count += 1
                if node.returns is not None:
                    type_ann_count += 1
                for arg in node.args.args:
                    if arg.annotation is not None:
                        type_ann_count += 1
            elif isinstance(node, ast.ClassDef):
                class_count += 1
                if ast.get_docstring(node):
                    docstring_count += 1
            elif isinstance(node, (ast.If, ast.For, ast.AsyncFor, ast.While)):
                branch_count += 1
            elif isinstance(node, (ast.Try, ast.With, ast.AsyncWith)):
                try_with_count += 1
            elif isinstance(
                node, (ast.ListComp, ast.SetComp, ast.DictComp, ast.GeneratorExp)
            ):
                comprehension_count += 1

    score = 0.0
    score += min(12.0, func_count * 4.0 + class_count * 5.0)
    score += min(8.0, branch_count * 1.5)
    score += min(8.0, try_with_count * 3.0)
    score += min(5.0, comprehension_count * 2.5)
    score += min(6.0, type_ann_count * 1.2)
    score += min(5.0, docstring_count * 2.5)
    return score


def score_python_sample(sample: Sample) -> float:
    """Score a Python sample in [0.0, 100.0] favoring rich, security-adjacent engineering."""
    combined_assistant = "\n\n".join(a for _, a in sample.all_turns())
    combined_all = f"{sample.user}\n{combined_assistant}"

    score = 22.0
    if sample.source == "magicoder_python":
        score += 12.0

    ast_ok, trees = validate_python_ast(combined_assistant)
    if ast_ok and trees:
        score += _score_python_ast(trees)

    sec_lib_hits = len(set(_PY_SEC_LIBS_RE.findall(combined_all)))
    score += min(16.0, sec_lib_hits * 4.0)

    # Reward balanced code + explanation without giant prose bloat
    fences = _CODE_FENCE_RE.findall(combined_assistant)
    code_chars = sum(len(f) for f in fences)
    prose_chars = max(0, len(combined_assistant) - code_chars)
    if fences and 60 <= prose_chars <= 2400:
        score += 8.0
    elif fences and prose_chars < 20:
        score += 1.0
    elif not fences:
        score -= 4.0

    length = len(combined_assistant)
    if 250 <= length <= 3500:
        score += 6.0
    elif length > 8000:
        score -= 6.0

    return max(0.0, min(100.0, round(score, 2)))


def score_cybersec_sample(sample: Sample) -> float:
    """Score a Cybersecurity sample in [0.0, 100.0] favoring artifacts, code, and concrete depth."""
    combined_assistant = "\n\n".join(a for _, a in sample.all_turns())
    combined_all = f"{sample.user}\n{combined_assistant}"

    score = 20.0

    tool_hits = len(set(m.lower() for m in _SEC_TOOLS_RE.findall(combined_all)))
    score += min(18.0, tool_hits * 4.5)

    cve_hits = len(set(m.upper() for m in _CVE_MITRE_RE.findall(combined_all)))
    score += min(12.0, cve_hits * 4.0)

    artifact_hits = len(_TECHNICAL_ARTIFACT_RE.findall(combined_assistant))
    score += min(14.0, artifact_hits * 2.5)

    code_blocks = _CODE_FENCE_RE.findall(combined_assistant)
    if code_blocks:
        score += min(14.0, 6.0 + len(code_blocks) * 4.0)

    step_hits = len(_STRUCTURED_STEPS_RE.findall(combined_assistant))
    score += min(10.0, step_hits * 1.5)

    fluff_hits = len(_GENERIC_FLUFF_RE.findall(combined_assistant))
    if fluff_hits:
        score -= min(25.0, 15.0 + (fluff_hits - 1) * 5.0)

    length = len(combined_assistant)
    if 300 <= length <= 5500:
        score += 8.0
    elif length < 160:
        score -= 6.0
    elif length > 9000:
        score -= 5.0

    return max(0.0, min(100.0, round(score, 2)))


def score_and_classify(samples: list[Sample]) -> list[Sample]:
    """Populate topic and quality_score for every sample in place."""
    for sample in samples:
        if sample.domain == "python":
            sample.topic = classify_python_topic(sample)
            sample.quality_score = score_python_sample(sample)
        else:
            sample.topic = classify_cybersec_topic(sample)
            sample.quality_score = score_cybersec_sample(sample)
    return samples
