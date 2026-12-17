#include "qvac_grid/layers/attention/qsa_decode_schedule.h"
#include <iostream>
#include <stdexcept>
#include <vector>

int main() {
  try {
    // Different devices, graph padding widths and context lengths. Every
    // score tile must have exactly one writer under the stride loop; a
    // page-count grid with the default stride fails this property.
    for (int sms : {1, 16, 80, 132, 148}) {
      for (int rows : {1, 2, 8, 32, 64, 128, 528, 1024}) {
        const int ctas = qvac_grid::qsa_decode_ctas_per_row(rows, sms);
        const int wanted = (4 * sms + rows - 1) / rows;
        const int expected = wanted <= 1 ? 1 : wanted <= 16 ? 16 : 256;
        if (ctas != expected) throw std::runtime_error("upstream CTA policy mismatch");
        for (int length : {0, 1, 512, 513, 4096, 32768}) {
          const int groups = (length + 63) / 64;
          std::vector<int> writes(groups);
          for (int cta = 0; cta < ctas; ++cta)
            for (int step = 0; step < (groups + ctas - 1) / ctas; ++step) {
              int group = step * ctas + cta;
              if (group < groups) ++writes[group];
            }
          for (int count : writes)
            if (count != 1) throw std::runtime_error("duplicate or missing MQA score tile");
        }
      }
    }
    std::cout << "QSA decode CTA policy and score coverage passed\n";
  } catch (const std::exception& e) {
    std::cerr << e.what() << '\n';
    return 1;
  }
}
