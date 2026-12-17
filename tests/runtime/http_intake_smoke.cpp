// IntakeSequencer / IntakeTurn: handlers reach the scheduler in intake
// order, whatever order their threads run in.

#include "qvac_grid/entrypoints/http_intake.h"

#include <chrono>
#include <cstdint>
#include <iostream>
#include <mutex>
#include <optional>
#include <random>
#include <stdexcept>
#include <string>
#include <thread>
#include <vector>

namespace {

void expect(bool condition, const std::string &message) {
  if (!condition)
    throw std::runtime_error(message);
}

// Threads start in reverse ticket order and dawdle randomly before
// submitting; the submissions still come out in ticket order. Every third
// handler submits nothing (a non-generation route or a rejected request)
// and only releases its turn, early or on destruction.
void submissions_follow_tickets() {
  constexpr int kHandlers = 24;
  qvac_grid::IntakeSequencer sequencer;
  std::vector<std::uint64_t> tickets;
  for (int index = 0; index < kHandlers; ++index)
    tickets.push_back(sequencer.issue());
  std::mutex mutex;
  std::vector<std::uint64_t> order;
  std::vector<std::thread> threads;
  for (int index = kHandlers - 1; index >= 0; --index) {
    threads.emplace_back([&, index] {
      std::mt19937 random(static_cast<unsigned>(index));
      std::this_thread::sleep_for(std::chrono::microseconds(random() % 2000));
      qvac_grid::IntakeTurn turn(sequencer, tickets[static_cast<std::size_t>(index)]);
      if (index % 3 == 1) {
        turn.release();  // proceeds without submitting, after its predecessors
        return;
      }
      if (index % 3 == 2)
        return;  // released on destruction
      turn.wait();
      {
        std::lock_guard lock(mutex);
        order.push_back(tickets[static_cast<std::size_t>(index)]);
      }
      turn.release();
      turn.release();  // idempotent
    });
  }
  for (std::thread &thread : threads)
    thread.join();
  std::vector<std::uint64_t> expected;
  for (int index = 0; index < kHandlers; ++index)
    if (index % 3 == 0)
      expected.push_back(tickets[static_cast<std::size_t>(index)]);
  expect(order == expected, "handlers did not reach the scheduler in intake order");
}

// A later ticket waits for an earlier one that has not submitted yet.
void later_ticket_waits() {
  qvac_grid::IntakeSequencer sequencer;
  const std::uint64_t first = sequencer.issue();
  const std::uint64_t second = sequencer.issue();
  std::optional<qvac_grid::IntakeTurn> first_turn;
  first_turn.emplace(sequencer, first);
  bool second_done = false;
  std::thread later([&] {
    qvac_grid::IntakeTurn turn(sequencer, second);
    turn.wait();
    second_done = true;
  });
  std::this_thread::sleep_for(std::chrono::milliseconds(50));
  expect(!second_done, "a later handler submitted before an earlier one");
  first_turn.reset();
  later.join();
  expect(second_done, "the later handler never got its turn");
}

}  // namespace

int main() {
  try {
    submissions_follow_tickets();
    later_ticket_waits();
    std::cout << "http intake smoke passed\n";
    return 0;
  } catch (const std::exception &error) {
    std::cerr << "qvac_grid_http_intake_smoke: " << error.what() << '\n';
    return 1;
  }
}
