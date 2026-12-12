//=============================================================================================================
/**
 * SPDX-License-Identifier: BSD-3-Clause
 * Copyright (c) 2026 MNE-CPP Authors
 *
 * @file     test_core_annotation_event_utils.cpp
 * @author   Christoph Dinh <christoph.dinh@mne-cpp.org>
 * @since    2.3.0
 * @date     May, 2026
 * @brief    Tests for Annotation / Event conversion utility functions.
 */

//=============================================================================================================
// INCLUDES
//=============================================================================================================

#include "../common/mne_test.h"
#include <mne/core/annotation_event_utils.h>
#include <mne/core/annotations.h>

//=============================================================================================================
// EIGEN INCLUDES
//=============================================================================================================

#include <Eigen/Core>

//=============================================================================================================
// STL INCLUDES
//=============================================================================================================

#include <map>
#include <string>
#include <cmath>

//=============================================================================================================
// USED NAMESPACES
//=============================================================================================================

using namespace mne;
using namespace Eigen;

//=============================================================================================================
/**
 * Tests for annotations_from_events, events_from_annotations, and count_annotations.
 */
class TestCoreAnnotationEventUtils
{
public:
    void testAnnotationsFromEvents();
    void testAnnotationsFromEventsWithMap();
    void testEventsFromAnnotations();
    void testEventsFromAnnotationsWithMap();
    void testRoundTrip();
    void testRoundTripAnnotations();
    void testCountAnnotations();
    void testEmptyInputs();
    void testFirstSampleOffset();
};

//=============================================================================================================

void TestCoreAnnotationEventUtils::testAnnotationsFromEvents()
{
    // 3 events at samples 0, 100, 200 with event ids 1, 2, 3
    MatrixXi events(3, 3);
    events << 0, 0, 1,
        100, 0, 2,
        200, 0, 3;

    const double sfreq = 100.0;
    Annotations annot = annotations_from_events(events, sfreq);

    MNE_COMPARE(annot.size(), std::size_t{3});

    // Check onsets
    MNE_COMPARE(annot[0].onset, 0.0);
    MNE_COMPARE(annot[1].onset, 1.0);
    MNE_COMPARE(annot[2].onset, 2.0);

    // Check durations are zero
    MNE_COMPARE(annot[0].duration, 0.0);
    MNE_COMPARE(annot[1].duration, 0.0);
    MNE_COMPARE(annot[2].duration, 0.0);

    // Without a map, descriptions should be the event id as string
    MNE_COMPARE(annot[0].description, std::string("1"));
    MNE_COMPARE(annot[1].description, std::string("2"));
    MNE_COMPARE(annot[2].description, std::string("3"));
}

//=============================================================================================================

void TestCoreAnnotationEventUtils::testAnnotationsFromEventsWithMap()
{
    MatrixXi events(3, 3);
    events << 0, 0, 1,
        100, 0, 2,
        200, 0, 3;

    std::map<int, std::string> descMap;
    descMap[1] = "auditory/left";
    descMap[2] = "auditory/right";
    // event id 3 not in map -> should fall back to "3"

    const double sfreq = 100.0;
    Annotations annot = annotations_from_events(events, sfreq, descMap);

    MNE_COMPARE(annot.size(), std::size_t{3});
    MNE_COMPARE(annot[0].description, std::string("auditory/left"));
    MNE_COMPARE(annot[1].description, std::string("auditory/right"));
    MNE_COMPARE(annot[2].description, std::string("3"));
}

//=============================================================================================================

void TestCoreAnnotationEventUtils::testEventsFromAnnotations()
{
    Annotations annot;
    annot.append(0.0, 0.0, "1");
    annot.append(1.0, 0.0, "2");
    annot.append(2.0, 0.0, "3");

    const double sfreq = 100.0;
    MatrixXi events = events_from_annotations(annot, sfreq);

    MNE_COMPARE(static_cast<int>(events.rows()), 3);
    MNE_COMPARE(static_cast<int>(events.cols()), 3);

    // Check samples
    MNE_COMPARE(events(0, 0), 0);
    MNE_COMPARE(events(1, 0), 100);
    MNE_COMPARE(events(2, 0), 200);

    // "before" column should be 0
    MNE_COMPARE(events(0, 1), 0);
    MNE_COMPARE(events(1, 1), 0);
    MNE_COMPARE(events(2, 1), 0);

    // event ids parsed from description strings
    MNE_COMPARE(events(0, 2), 1);
    MNE_COMPARE(events(1, 2), 2);
    MNE_COMPARE(events(2, 2), 3);
}

//=============================================================================================================

void TestCoreAnnotationEventUtils::testEventsFromAnnotationsWithMap()
{
    Annotations annot;
    annot.append(0.0, 0.0, "auditory/left");
    annot.append(1.0, 0.0, "auditory/right");
    annot.append(2.0, 0.0, "visual");

    std::map<std::string, int, std::less<>> eventIds;
    eventIds["auditory/left"] = 1;
    eventIds["auditory/right"] = 2;
    // "visual" not in map and not parseable as int -> event_id = 0

    const double sfreq = 100.0;
    MatrixXi events = events_from_annotations(annot, sfreq, eventIds);

    MNE_COMPARE(static_cast<int>(events.rows()), 3);
    MNE_COMPARE(events(0, 2), 1);
    MNE_COMPARE(events(1, 2), 2);
    MNE_COMPARE(events(2, 2), 0);
}

//=============================================================================================================

void TestCoreAnnotationEventUtils::testRoundTrip()
{
    // events -> annotations -> events
    MatrixXi original(4, 3);
    original << 0, 0, 10,
        500, 0, 20,
        1000, 0, 30,
        1500, 0, 10;

    const double sfreq = 500.0;

    std::map<int, std::string> descMap;
    descMap[10] = "stim_a";
    descMap[20] = "stim_b";
    descMap[30] = "stim_c";

    std::map<std::string, int, std::less<>> idMap;
    idMap["stim_a"] = 10;
    idMap["stim_b"] = 20;
    idMap["stim_c"] = 30;

    Annotations annot = annotations_from_events(original, sfreq, descMap);
    MatrixXi recovered = events_from_annotations(annot, sfreq, idMap);

    MNE_COMPARE(static_cast<int>(recovered.rows()), static_cast<int>(original.rows()));
    for (int i = 0; i < static_cast<int>(original.rows()); ++i) {
        MNE_COMPARE(recovered(i, 0), original(i, 0));
        MNE_COMPARE(recovered(i, 2), original(i, 2));
    }
}

//=============================================================================================================

void TestCoreAnnotationEventUtils::testRoundTripAnnotations()
{
    // annotations -> events -> annotations
    Annotations original;
    original.append(0.0, 0.0, "5");
    original.append(0.5, 0.0, "10");
    original.append(1.0, 0.0, "15");

    const double sfreq = 1000.0;

    MatrixXi events = events_from_annotations(original, sfreq);
    Annotations recovered = annotations_from_events(events, sfreq);

    MNE_COMPARE(recovered.size(), original.size());
    for (std::size_t i = 0; i < original.size(); ++i) {
        MNE_VERIFY(std::abs(recovered[i].onset - original[i].onset) < 1e-9);
        MNE_COMPARE(recovered[i].description, original[i].description);
    }
}

//=============================================================================================================

void TestCoreAnnotationEventUtils::testCountAnnotations()
{
    Annotations annot;
    annot.append(0.0, 0.0, "BAD");
    annot.append(1.0, 0.0, "stimulus");
    annot.append(2.0, 0.0, "BAD");
    annot.append(3.0, 0.0, "stimulus");
    annot.append(4.0, 0.0, "BAD");
    annot.append(5.0, 0.0, "response");

    const auto counts = count_annotations(annot);

    MNE_COMPARE(counts.size(), std::size_t{3});
    MNE_COMPARE(counts.at("BAD"), 3);
    MNE_COMPARE(counts.at("stimulus"), 2);
    MNE_COMPARE(counts.at("response"), 1);
}

//=============================================================================================================

void TestCoreAnnotationEventUtils::testEmptyInputs()
{
    // Empty events
    MatrixXi emptyEvents(0, 3);
    Annotations annot = annotations_from_events(emptyEvents, 100.0);
    MNE_VERIFY(annot.empty());

    // Empty annotations
    Annotations emptyAnnot;
    MatrixXi events = events_from_annotations(emptyAnnot, 100.0);
    MNE_COMPARE(static_cast<int>(events.rows()), 0);

    // Count of empty
    const auto counts = count_annotations(emptyAnnot);
    MNE_VERIFY(counts.empty());
}

//=============================================================================================================

void TestCoreAnnotationEventUtils::testFirstSampleOffset()
{
    const int firstSample = 1000;
    const double sfreq = 200.0;

    // Events with samples relative to firstSample
    MatrixXi events(2, 3);
    events << 1000, 0, 1,
        1200, 0, 2;

    Annotations annot = annotations_from_events(events, sfreq, std::map<int, std::string>(), firstSample);

    MNE_COMPARE(annot.size(), std::size_t{2});
    MNE_VERIFY(std::abs(annot[0].onset - 0.0) < 1e-9); // (1000 - 1000) / 200 = 0.0
    MNE_VERIFY(std::abs(annot[1].onset - 1.0) < 1e-9); // (1200 - 1000) / 200 = 1.0

    // Convert back with firstSample
    MatrixXi recovered = events_from_annotations(annot, sfreq, std::map<std::string, int, std::less<>>(), firstSample);

    MNE_COMPARE(recovered(0, 0), 1000);
    MNE_COMPARE(recovered(1, 0), 1200);
}

//=============================================================================================================

MNE_TEST_MAIN(TestCoreAnnotationEventUtils, MNE_TEST(testAnnotationsFromEvents), MNE_TEST(testAnnotationsFromEventsWithMap), MNE_TEST(testEventsFromAnnotations), MNE_TEST(testEventsFromAnnotationsWithMap), MNE_TEST(testRoundTrip), MNE_TEST(testRoundTripAnnotations), MNE_TEST(testCountAnnotations), MNE_TEST(testEmptyInputs), MNE_TEST(testFirstSampleOffset))
