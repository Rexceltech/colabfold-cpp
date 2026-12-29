// Offline regression for case-insensitive CIF keyword and global_ quoting in lf::input::quote / cif.
// c++ -std=c++17 -O2 featurise/input_files_quote_roundtrip_test.cpp -o /tmp/input_files_quote_roundtrip_test && /tmp/input_files_quote_roundtrip_test
#include "input_files.h"
#include <cassert>
#include <iostream>
#include <string>
#include <vector>

int main() {
  const std::vector<std::string> values = {
      "DATA_1", "Data_X", "SAVE_A", "LOOP_", "LoOp_", "STOP_", "GLOBAL_", "global_", "plain_value",
      "", "$var", "[Fe4S4]", "]bracket", "_lead", ";leadsemi", ";a'b", "a\vb", "a\fb",
      "foo[1]", "a$b", "a_b", "a;b", "O5'", "C1\"", "both 'sq' \"dq\"", "line1\nline2",
      std::string(520, 'X'), std::string(520, 'Y') + " z"
  };
  assert(lf::input::quote("") == "''" && rfd4p::cif::quote("", "?") == "?");
  assert(lf::input::quote("$var") == "'$var'" && lf::input::quote("[Fe4S4]") == "'[Fe4S4]'");
  assert(lf::input::quote("]bracket") == "']bracket'" && lf::input::quote("a\vb") == "'a\vb'");
  assert(lf::input::quote("a\fb") == "'a\fb'" && lf::input::quote("foo[1]") == "foo[1]");
  assert(lf::input::quote("a$b") == "a$b" && lf::input::quote("a;b") == "a;b");

  lf::input::Block block;
  block["meta"]["val"] = values;
  const std::string text = lf::input::serialize(block, "roundtrip", false);
  assert(text == lf::input::serialize(block, "roundtrip", true));
  const auto parsed = lf::input::cif(text);
  assert(parsed.count("meta") && parsed.at("meta").count("val") && parsed.at("meta").at("val") == values);

  // Parallel stripe parity (>= 4096 rows, 4 cols) with mmCIF 1.1 tokens + empty/multiline cells.
  lf::input::Block big;
  for (size_t i = 0; i < 4200; ++i) {
    big["tbl"]["c0"].push_back(std::to_string(i));
    big["tbl"]["c1"].push_back(values[i % values.size()]);
    big["tbl"]["c2"].push_back("ALA");
    big["tbl"]["c3"].push_back(i % 7 == 0 ? "O5'" : "CA");
  }
  const std::string bigSer = lf::input::serialize(big, "big", false);
  const std::string bigPar = lf::input::serialize(big, "big", true);
  assert(bigSer == bigPar && lf::input::cif(bigPar).at("tbl") == big.at("tbl"));

  // Unrepresentable semicolon delimiters throw identically across serial and parallel paths.
  for (const std::string& bad : std::vector<std::string>{";a\nb", "a\n;b", "a\r;b", ";a' \"b\""}) {
    auto expectBad = [&](const lf::input::Block& b, bool par) {
      bool threw = false;
      try { (void)lf::input::serialize(b, "bad", par); }
      catch (const std::runtime_error& e) {
        threw = std::string(e.what()) == "CIF value contains an unrepresentable semicolon delimiter";
      }
      assert(threw);
    };
    lf::input::Block smallBad;
    smallBad["t"]["x"] = {bad};
    expectBad(smallBad, false);
    big["tbl"]["c1"][4100] = bad;
    expectBad(big, true);
    big["tbl"]["c1"][4100] = "ok";
  }

  // Unquoted global_ used as a missing value must be rejected by lf::input::cif as a control token.
  bool rejected = false;
  try {
    (void)lf::input::cif("data_x\n_meta.val global_\n");
  } catch (const std::runtime_error&) {
    rejected = true;
  }
  assert(rejected);

  std::cout << "lf::input::quote mmCIF 1.1 and buffered serialize roundtrip tests passed\n";
  return 0;
}
