#ifndef MOSAIC_ODE_TELEMETRY_HPP
#define MOSAIC_ODE_TELEMETRY_HPP

#include "mosaic_ode/c_api.h"

#include <array>
#include <cstddef>
#include <cstdint>
#include <type_traits>

namespace mosaic_ode {

static_assert(std::is_standard_layout_v<mosaic_work_counters>,
              "mosaic_work_counters must have standard C ABI layout");
static_assert(std::is_trivially_copyable_v<mosaic_work_counters>,
              "mosaic_work_counters must be trivially copyable");
static_assert(sizeof(mosaic_work_counters) == 26 * sizeof(std::uint64_t),
              "mosaic_work_counters must stay tightly packed with 26 uint64_t fields");

struct DefectKey {
    std::uint64_t attempt_id{0};
    std::uint32_t slot_index{0};
    std::uint32_t port_tag{0};

    [[nodiscard]] constexpr bool operator==(const DefectKey &other) const noexcept {
        return attempt_id == other.attempt_id && slot_index == other.slot_index &&
               port_tag == other.port_tag;
    }
};

// Zero-heap-allocation unique defect ownership ledger per attempt/slab (M10-N01 R4).
template <std::size_t Capacity = 64>
class UniqueDefectLedger {
public:
    constexpr void reset() noexcept { size_ = 0; }

    [[nodiscard]] mosaic_status register_defect(DefectKey key) noexcept {
        for (std::size_t i = 0; i < size_; ++i) {
            if (entries_[i] == key) {
                return MOSAIC_INVALID_ARGUMENT;  // Duplicate defect ownership prohibited.
            }
        }
        if (size_ >= Capacity) {
            return MOSAIC_RESOURCE_EXHAUSTED;
        }
        entries_[size_++] = key;
        return MOSAIC_OK;
    }

    [[nodiscard]] constexpr std::size_t size() const noexcept { return size_; }

private:
    std::array<DefectKey, Capacity> entries_{};
    std::size_t size_{0};
};

// Work-conserving attempt transaction: accepted, rejected, discarded shadow probes,
// and fatal/partial stops NEVER drop attempted callback, linear, or GPU work (N01-A4).
class AttemptWorkTransaction {
public:
    explicit AttemptWorkTransaction(mosaic_work_counters *parent) noexcept : parent_(parent) {
        mosaic_work_counters_reset(&local_);
    }

    AttemptWorkTransaction(const AttemptWorkTransaction &) = delete;
    AttemptWorkTransaction &operator=(const AttemptWorkTransaction &) = delete;

    ~AttemptWorkTransaction() noexcept {
        if (!finalized_ && parent_ != nullptr) {
            mosaic_work_counters_accumulate(parent_, &local_);
            finalized_ = true;
        }
    }

    [[nodiscard]] mosaic_work_counters &local() noexcept { return local_; }
    [[nodiscard]] const mosaic_work_counters &local() const noexcept { return local_; }

    void commit_accepted() noexcept {
        if (finalized_) return;
        if (parent_ != nullptr) {
            mosaic_work_counters_accumulate(parent_, &local_);
            parent_->accepted_steps += 1;
        }
        finalized_ = true;
    }

    void abort_rejected() noexcept {
        if (finalized_) return;
        if (parent_ != nullptr) {
            mosaic_work_counters_accumulate(parent_, &local_);
            parent_->rejected_steps += 1;
        }
        finalized_ = true;
    }

    void abort_shadow_discarded() noexcept {
        if (finalized_) return;
        if (parent_ != nullptr) {
            mosaic_work_counters_accumulate(parent_, &local_);
            parent_->shadow_probes_discarded += 1;
        }
        finalized_ = true;
    }

    void abort_failure() noexcept {
        if (finalized_) return;
        if (parent_ != nullptr) {
            mosaic_work_counters_accumulate(parent_, &local_);
        }
        finalized_ = true;
    }

private:
    mosaic_work_counters *parent_{nullptr};
    mosaic_work_counters local_{};
    bool finalized_{false};
};

}  // namespace mosaic_ode

#endif
