#include "qvac_grid/managers/admission_budget.h"
#include <iostream>

int main() {
  std::int64_t limit, running, free, held, pending, admitted_pending, beam, admitted;
  while (std::cin >> limit >> running >> free >> held >> pending >> admitted_pending >>
         beam >> admitted) {
    std::cout << qvac_grid::get_num_allocatable_reqs(limit, running, free, held,
        pending, beam ? std::optional<std::int64_t>(beam) : std::nullopt,
        admitted_pending) << ' '
      << qvac_grid::admission_no_token_batch_is_full(admitted, running) << '\n';
  }
}
