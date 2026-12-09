// A tiny test runner: named checks, a summary, and a failing exit code.

let failures = 0;
let passes = 0;

export function check(name: string, ok: boolean, detail = "") {
  if (ok) passes++;
  else failures++;
  console.log(`${ok ? "  ok  " : " FAIL "} ${name}${detail ? `  (${detail})` : ""}`);
}

export function section(title: string) {
  console.log(`\n${title}`);
}

export function finish() {
  console.log(`\n${passes} passed, ${failures} failed`);
  if (failures) process.exit(1);
}
