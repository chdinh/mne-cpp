//=============================================================================================================
/**
 * SPDX-License-Identifier: BSD-3-Clause
 * Copyright (c) 2026 MNE-CPP Authors
 *
 * @file     gif_writer.h
 * @author   Christoph Dinh <christoph.dinh@mne-cpp.org>
 * @since    3.0.0
 * @date     January 2027
 * @brief    GIFWriter: an animation written frame by frame, which every browser, viewer and slide program plays.
 */

#ifndef BASE_GIF_WRITER_H
#define BASE_GIF_WRITER_H

//=============================================================================================================
// INCLUDES
//=============================================================================================================

#include "base_global.h"
#include "error.h"

//=============================================================================================================
// STL INCLUDES
//=============================================================================================================

#include <filesystem>
#include <fstream>
#include <string_view>

//=============================================================================================================
// DEFINE NAMESPACE mne
//=============================================================================================================

namespace mne
{

class RasterImage;

//=============================================================================================================
/**
 * Writes an animated GIF that plays its frames in a loop. Each frame has its own 256 colours: a frame with no more is
 * stored exactly, others with the nearest ones. Only the frame being added is in memory, so a movie may be long.
 *
 * The file appears under its name when finish() succeeds. Until then it is written beside it, so an earlier animation
 * is kept if the new one fails or is cancelled.
 *
 * @code
 * auto movie = GIFWriter::create("movie.gif", 640, 480, 100, "dSPM from 50 to 150 ms");
 * bool written = movie.has_value();
 * for (std::size_t i = 0; written && i < times.size(); ++i) {
 *     written = movie->add(draw(times[i])).has_value();
 * }
 * written = written && movie->finish().has_value();
 * @endcode
 *
 * @brief Animated GIF, written frame by frame.
 *
 * @snippet ex_base/main.cpp gif_writer_usage
 *
 * @since 3.0.0
 */
class BASESHARED_EXPORT GIFWriter
{
public:
    //=========================================================================================================
    /**
     * Starts an animation.
     *
     * @param[in] path       The file to write.
     * @param[in] width      Width of every frame in pixels, 1 to 65535.
     * @param[in] height     Height of every frame in pixels, 1 to 65535.
     * @param[in] delay_ms   How long each frame is shown in ms, 20 to 655350. GIF counts in steps of 10 ms, and
     *                       programs play frames of less than 20 ms much slower.
     * @param[in] comment    What the animation shows, stored in the file; may be empty.
     *
     * @return The writer, InvalidArgument for a size or delay out of range, or Io if the file cannot be written.
     *
     * @since 3.0.0
     */
    [[nodiscard]] static Expected<GIFWriter> create(const std::filesystem::path& path, int width, int height, int delay_ms, std::string_view comment = {});

    GIFWriter(const GIFWriter&) = delete;
    GIFWriter& operator=(const GIFWriter&) = delete;
    GIFWriter(GIFWriter&& other) noexcept;
    GIFWriter& operator=(GIFWriter&&) = delete;

    /** Removes an animation that was not finished. */
    ~GIFWriter();

    //=========================================================================================================
    /**
     * @param[in] frame   The next frame, of the size given to create().
     *
     * @return InvalidArgument for a frame of another size, or Io if it cannot be written.
     *
     * @since 3.0.0
     */
    [[nodiscard]] Expected<void> add(const RasterImage& frame);

    //=========================================================================================================
    /**
     * Ends the animation and gives the file its name.
     *
     * @return InvalidArgument if there is no frame, or Io if the file cannot be completed.
     *
     * @since 3.0.0
     */
    [[nodiscard]] Expected<void> finish();

private:
    GIFWriter() = default;

    std::filesystem::path m_path; /**< The file, once it is finished. */
    std::filesystem::path m_part; /**< Where it is written until then; empty once it is finished. */
    std::ofstream m_stream;       /**< The file being written. */
    int m_width = 0;              /**< Width of the frames. */
    int m_height = 0;             /**< Height of the frames. */
    int m_delay = 0;              /**< Time of a frame in hundredths of a second. */
    int m_frames = 0;             /**< Frames written. */
};

} // namespace mne

#endif // BASE_GIF_WRITER_H
