//=============================================================================================================
/**
 * SPDX-License-Identifier: BSD-3-Clause
 * Copyright (c) 2026 MNE-CPP Authors
 *
 * @file     test_fwd_python.cpp
 * @author   Christoph Dinh <christoph.dinh@mne-cpp.org>
 * @since    2.4.0
 * @date     October 2026
 * @brief    Checks field gradients and label / fixed-orientation forward solutions against independent references.
 *
 * Two oracles:
 *
 * 1. Every analytic dipole-position gradient must be the derivative of the
 *    matching field function, checked by central finite differences.
 *
 * 2. A forward solution restricted to lh.V1 must reproduce the V1 columns of
 *    the MNE-C reference ref-sample_audvis-meg-eeg-oct-6-fwd.fif, also when
 *    computed in MRI coordinates, from an ASCII transform, or for one sensor
 *    type only. Its fixed orientation version must match mne-python:
 *
 *      fx = mne.convert_forward_solution(ref, surf_ori=True, force_fixed=True,
 *                                        use_cps=False)
 *      np.abs(fx['sol']['data'][:, sel]).sum()  ->  165133.28497793473
 */

//=============================================================================================================
// INCLUDES
//=============================================================================================================

#include "../common/mne_test.h"
#include "../common/scoped_log_capture.h"
#include <mne/fwd/bem/conductor_model.h>
#include <mne/fwd/compute/sensor_coil_set.h>
#include <mne/fwd/bem/eeg_sphere_model.h>
#include <mne/fwd/bem/eeg_sphere_model_set.h>
#include <mne/fwd/compute/forward_solver.h>
#include <mne/fwd/compute/forward_solver_settings.h>
#include <mne/core/channel_name.h>
#include <mne/core/raw.h>
#include <mne/io/fiff/fiff_raw_io.h>
#include <mne/core/transform.h>
#include <mne/base/string_utils.h>
#include <mne/base/log.h>
#include <mne/fwd/forward.h>
#include <mne/fs/label.h>
#include <mne/io/fiff/fiff_trans_io.h>
#include <mne/base/temporary_directory.h>

//=============================================================================================================
// EIGEN INCLUDES
//=============================================================================================================

#include <Eigen/Core>

//=============================================================================================================
// STL INCLUDES
//=============================================================================================================

#include <cmath>
#include <functional>
#include <memory>
#include <format>
#include <string>
#include <filesystem>
#include <fstream>
#include <utility>

//=============================================================================================================
// USED NAMESPACES
//=============================================================================================================

using namespace mne;
using namespace Eigen;

namespace
{

using FieldFunc = std::function<int(const Vector3f&, const Vector3f&, VectorXf&)>;
using GradFunc = std::function<int(const Vector3f&, const Vector3f&, VectorXf&, VectorXf&, VectorXf&, VectorXf&)>;

} // namespace

//=============================================================================================================
/**
 * DECLARE CLASS TestFwdPython
 *
 * @brief Checks forward-model gradients and restricted forward solutions.
 */
class TestFwdPython
{
private:
    static std::string data(const std::string& file);
    std::shared_ptr<ForwardSolverSettings> settings(bool fixedOri, bool grad);
    void checkGradient(const FieldFunc& field, const GradFunc& grad, int n);

    mne::TemporaryDirectory m_dir;
    std::string m_labelPath;
    Raw m_raw;
    std::vector<ChannelInfo> m_meg;
    std::vector<ChannelInfo> m_eeg;
    Forward m_ref;
    VectorXi m_v1Sel;

public:
    void initTestCase();

    void gradient_sphereMeg();
    void gradient_bemMeg_data();
    void gradient_bemMeg();
    void gradient_bemEeg_data();
    void gradient_bemEeg();
    void gradient_sphereEeg();

    void labelForward_free();
    void labelForward_fixed();
    void labelForward_variants_data();
    void labelForward_variants();
    void sphereForward_data();
    void sphereForward();
    void sphereForward_modelFile();
    void ctfCompensatedForward_data();
    void ctfCompensatedForward();
};

//=============================================================================================================
// DEFINE METHODS
//=============================================================================================================

std::string TestFwdPython::data(const std::string& file)
{
    return mne::utf8_from_path(mne::executable_dir()) + "/../resources/data/mne-cpp-test-data/" + file;
}

//=============================================================================================================

void TestFwdPython::initTestCase()
{
    const std::string refPath = data("Result/ref-sample_audvis-meg-eeg-oct-6-fwd.fif");
    if (!std::filesystem::exists(mne::path_from_utf8(refPath))) {
        MNE_SKIP("Reference forward solution not found");
    }
    MNE_VERIFY(m_dir.is_valid());

    m_raw = read_raw_fif(data("MEG/sample/sample_audvis_trunc_raw.fif")).value();
    for (const ChannelInfo& ch : m_raw.info.chs) {
        if (ch.kind == FIFFV_MEG_CH) {
            m_meg.push_back(ch);
        } else if (ch.kind == FIFFV_EEG_CH) {
            m_eeg.push_back(ch);
        }
    }

    m_ref = Forward(refPath);
    MNE_VERIFY(!m_ref.empty());
    // The reference stores "MEG0113", the measurement "MEG 0113": compare against the measurement's spelling.
    for (std::string& name : m_ref.sol.row_names) {
        const int k = mne::channel_index(m_raw.info.ch_names, name);
        MNE_VERIFY(k >= 0);
        name = m_raw.info.ch_names[static_cast<std::size_t>(k)];
    }

    // MNE-C assigns labels to a hemisphere by the "-lh.label" suffix.
    m_labelPath = mne::utf8_from_path(m_dir.file_path("V1-lh.label"));
    std::error_code copyError;
    MNE_VERIFY(std::filesystem::copy_file(mne::path_from_utf8(data("subjects/sample/label/lh.V1.label")), mne::path_from_utf8(m_labelPath), copyError));

    Label v1;
    MNE_VERIFY(Label::read(m_labelPath, v1));
    std::vector<SourceIndex> sel;
    m_ref.src.label_src_vertno_sel(v1, sel);
    m_v1Sel = index_values<VectorXi>(sel);
    MNE_COMPARE(static_cast<int>(m_v1Sel.size()), 70);
}

//=============================================================================================================

void TestFwdPython::checkGradient(const FieldFunc& field, const GradFunc& grad, int n)
{
    // Dipoles at a few depths and orientations inside the inner skull.
    const std::vector<std::pair<Vector3f, Vector3f>> dipoles{
        {Vector3f(0.0f, 0.0f, 0.06f), Vector3f(1.0f, 0.0f, 0.0f)},
        {Vector3f(0.02f, -0.01f, 0.05f), Vector3f(0.0f, 1.0f, 0.0f)},
        {Vector3f(-0.03f, 0.02f, 0.04f), Vector3f(0.3f, -0.4f, 0.866f)},
    };

    // Central differences with h = 0.1 mm: truncation error is ~(h/d)^2 with
    // d ~ 3 cm, float round-off ~1e-7 / (h/d) ~ 3e-5. 1% of the gradient norm
    // is far above both and far below a wrong sign or a swapped component.
    const float h = 1e-4f;
    for (const auto& [rd, Q] : dipoles) {
        VectorXf val(n), gx(n), gy(n), gz(n);
        MNE_COMPARE(grad(rd, Q, val, gx, gy, gz), 0);

        VectorXf direct(n);
        MNE_COMPARE(field(rd, Q, direct), 0);
        MNE_VERIFY2((val - direct).norm() <= 1e-5f * direct.norm(), "gradient call returned a different field value");

        const VectorXf* analytic[3] = {&gx, &gy, &gz};
        for (int c = 0; c < 3; ++c) {
            Vector3f step = Vector3f::Zero();
            step(c) = h;
            VectorXf plus(n), minus(n);
            MNE_COMPARE(field(rd + step, Q, plus), 0);
            MNE_COMPARE(field(rd - step, Q, minus), 0);
            const VectorXf numeric = (plus - minus) / (2.0f * h);
            const float rel = (*analytic[c] - numeric).norm() / numeric.norm();
            MNE_VERIFY2(rel < 1e-2f, std::format("d/d{} relative error {} at ({}, {}, {})", static_cast<char>('x' + c), rel, rd.x(), rd.y(), rd.z()));
        }
    }
}

//=============================================================================================================

void TestFwdPython::gradient_sphereMeg()
{
    auto defs = SensorCoilSet::read_coil_defs((mne::utf8_from_path(mne::executable_dir()) + "/../resources/general/coilDefinitions/coil_def.dat"));
    MNE_VERIFY(defs != nullptr);
    auto coils = defs->create_meg_coils(m_meg, static_cast<int>(m_meg.size()), FWD_COIL_ACCURACY_ACCURATE, m_raw.info.dev_head_t);
    MNE_VERIFY(coils != nullptr);

    float r0[3] = {0.0f, 0.0f, 0.04f};
    const int n = coils->ncoil();
    checkGradient(
        [&](const Vector3f& rd, const Vector3f& Q, VectorXf& B) { return ConductorModel::fwd_sphere_field(rd, Q, *coils, B, r0); },
        [&](const Vector3f& rd, const Vector3f& Q, VectorXf& B, VectorXf& x, VectorXf& y, VectorXf& z) { return ConductorModel::fwd_sphere_field_grad(rd, Q, *coils, B, x, y, z, r0); },
        n);
}

//=============================================================================================================

void TestFwdPython::gradient_bemMeg_data()
{
    mne::test::add_column<int>("method");
    mne::test::new_row("constant collocation") << static_cast<int>(FWD_BEM_CONSTANT_COLL);
    mne::test::new_row("linear collocation") << static_cast<int>(FWD_BEM_LINEAR_COLL);
}

//=============================================================================================================

void TestFwdPython::gradient_bemMeg()
{
    MNE_FETCH(int, method);

    auto model = ConductorModel::fwd_bem_load_homog_surface(data("subjects/sample/bem/sample-5120-bem.fif"));
    MNE_VERIFY(model != nullptr);
    MNE_COMPARE(model->fwd_bem_load_recompute_solution(data("subjects/sample/bem/sample-5120-bem-sol.fif"), method, 0), 0);
    MNE_COMPARE(model->bem_method, method);
    model->fwd_bem_set_head_mri_t(read_trans(data("MEG/sample/all-trans.fif"), FIFFV_COORD_MRI, FIFFV_COORD_HEAD).value());

    auto defs = SensorCoilSet::read_coil_defs((mne::utf8_from_path(mne::executable_dir()) + "/../resources/general/coilDefinitions/coil_def.dat"));
    auto coils = defs->create_meg_coils(m_meg, static_cast<int>(m_meg.size()), FWD_COIL_ACCURACY_NORMAL, m_raw.info.dev_head_t);
    MNE_COMPARE(model->fwd_bem_specify_coils(coils.get()), 0);

    ConductorModel* m = model.get();
    checkGradient(
        [&](const Vector3f& rd, const Vector3f& Q, VectorXf& B) { return ConductorModel::fwd_bem_field(rd, Q, *coils, B, m); },
        [&](const Vector3f& rd, const Vector3f& Q, VectorXf& B, VectorXf& x, VectorXf& y, VectorXf& z) { return ConductorModel::fwd_bem_field_grad(rd, Q, *coils, B, x, y, z, m); },
        coils->ncoil());
}

//=============================================================================================================

void TestFwdPython::gradient_bemEeg_data()
{
    gradient_bemMeg_data();
}

//=============================================================================================================

void TestFwdPython::gradient_bemEeg()
{
    MNE_FETCH(int, method);

    auto model = ConductorModel::fwd_bem_load_three_layer_surfaces(data("subjects/sample/bem/sample-1280-1280-1280-bem.fif"));
    MNE_VERIFY(model != nullptr);
    MNE_COMPARE(model->fwd_bem_load_recompute_solution(data("subjects/sample/bem/sample-1280-1280-1280-bem-sol.fif"), method, 0), 0);
    MNE_COMPARE(model->bem_method, method);
    model->fwd_bem_set_head_mri_t(read_trans(data("MEG/sample/all-trans.fif"), FIFFV_COORD_MRI, FIFFV_COORD_HEAD).value());

    auto els = SensorCoilSet::create_eeg_els(m_eeg, static_cast<int>(m_eeg.size()));
    MNE_VERIFY(els != nullptr);
    MNE_COMPARE(model->fwd_bem_specify_els(els.get()), 0);

    ConductorModel* m = model.get();
    checkGradient(
        [&](const Vector3f& rd, const Vector3f& Q, VectorXf& V) { return ConductorModel::fwd_bem_pot_els(rd, Q, *els, V, m); },
        [&](const Vector3f& rd, const Vector3f& Q, VectorXf& V, VectorXf& x, VectorXf& y, VectorXf& z) { return ConductorModel::fwd_bem_pot_grad_els(rd, Q, *els, V, x, y, z, m); },
        els->ncoil());
}

//=============================================================================================================

void TestFwdPython::gradient_sphereEeg()
{
    std::unique_ptr<EEGSphereModelSet> set(EEGSphereModelSet::fwd_add_default_eeg_sphere_model(nullptr));
    MNE_VERIFY(set != nullptr);
    std::unique_ptr<EEGSphereModel> model(set->fwd_select_eeg_sphere_model("Default"));
    MNE_VERIFY(model != nullptr);
    MNE_VERIFY(model->fwd_setup_eeg_sphere_model(0.09f, true, 3));
    model->r0 = Vector3f(0.0f, 0.0f, 0.04f);

    auto els = SensorCoilSet::create_eeg_els(m_eeg, static_cast<int>(m_eeg.size()));
    MNE_VERIFY(els != nullptr);

    EEGSphereModel* m = model.get();
    checkGradient(
        [&](const Vector3f& rd, const Vector3f& Q, VectorXf& V) { return EEGSphereModel::fwd_eeg_spherepot_coil(rd, Q, *els, V, m); },
        [&](const Vector3f& rd, const Vector3f& Q, VectorXf& V, VectorXf& x, VectorXf& y, VectorXf& z) { return EEGSphereModel::fwd_eeg_spherepot_grad_coil(rd, Q, *els, V, x, y, z, m); },
        els->ncoil());
}

//=============================================================================================================

std::shared_ptr<ForwardSolverSettings> TestFwdPython::settings(bool fixedOri, bool grad)
{
    // mne_forward_solution --meg --eeg --accurate --mindist 5 --label V1-lh.label
    auto s = std::make_shared<ForwardSolverSettings>();
    s->include_meg = true;
    s->include_eeg = true;
    s->accurate = true;
    s->fixed_ori = fixedOri;
    s->compute_grad = grad;
    s->srcname = data("subjects/sample/bem/sample-oct-6-src.fif");
    s->measname = data("MEG/sample/sample_audvis_trunc_raw.fif");
    s->mriname = data("MEG/sample/all-trans.fif");
    s->transname.clear();
    s->bemname = data("subjects/sample/bem/sample-1280-1280-1280-bem.fif");
    s->mindist = 5.0f / 1000.0f;
    s->solname = mne::utf8_from_path(m_dir.file_path(fixedOri ? "fixed-fwd.fif" : "free-fwd.fif"));
    // The second name has no hemisphere tag and is skipped with a warning, as in MNE-C.
    s->labels = {m_labelPath, m_dir.file_path("unassigned.label")};
    s->nlabel = static_cast<int>(s->labels.size());
    s->pInfo = std::make_shared<Info>(m_raw.info);
    s->checkIntegrity();
    return s;
}

//=============================================================================================================

void TestFwdPython::labelForward_free()
{
    auto fwd = std::make_shared<ForwardSolver>(settings(false, true))->calculateFwd();
    MNE_VERIFY(fwd != nullptr);

    MNE_COMPARE(fwd->nsource, 70);
    MNE_COMPARE(fwd->src[0].nuse, 70);
    MNE_COMPARE(fwd->src[1].nuse, 0);
    MNE_COMPARE(fwd->nchan, m_ref.nchan);
    MNE_COMPARE(fwd->sol.row_names, m_ref.sol.row_names);
    MNE_COMPARE(static_cast<int>(static_cast<Eigen::Index>(fwd->sol.data.extent(1))), 3 * 70);
    MNE_COMPARE(static_cast<int>(fwd->source_rr.rows()), 70);
    MNE_COMPARE(static_cast<int>(fwd->source_nn.rows()), 3 * 70);

    // Each source column must equal the matching reference column. The
    // reference was computed by MNE-C with the same model; 1e-4 relative per
    // column is the tolerance test_fwd_forward uses for the full
    // solution, and a column from a neighbouring source differs by >10%.
    for (int i = 0; i < 70; ++i) {
        for (int c = 0; c < 3; ++c) {
            const VectorXd ref = Eigen::Map<const Eigen::MatrixXd>(m_ref.sol.data.data_handle(), static_cast<Eigen::Index>(m_ref.sol.data.extent(0)), static_cast<Eigen::Index>(m_ref.sol.data.extent(1))).col(3 * m_v1Sel(i) + c);
            const VectorXd got = Eigen::Map<const Eigen::MatrixXd>(fwd->sol.data.data_handle(), static_cast<Eigen::Index>(fwd->sol.data.extent(0)), static_cast<Eigen::Index>(fwd->sol.data.extent(1))).col(3 * i + c);
            MNE_VERIFY2((got - ref).norm() <= 1e-4 * ref.norm(), std::format("source {} component {} differs by {}", i, c, (got - ref).norm() / ref.norm()));
        }
        MNE_VERIFY((fwd->source_rr.row(i) - m_ref.source_rr.row(m_v1Sel(i))).norm() < 1e-6f);
    }

    // Position derivatives: three per dipole component, nine per source.
    MNE_COMPARE(static_cast<int>(static_cast<Eigen::Index>(fwd->sol_grad.data.extent(0))), fwd->nchan);
    MNE_COMPARE(static_cast<int>(static_cast<Eigen::Index>(fwd->sol_grad.data.extent(1))), 9 * 70);
    for (int k = 0; k < static_cast<Eigen::Index>(fwd->sol_grad.data.extent(1)); ++k) {
        MNE_VERIFY2(Eigen::Map<const Eigen::MatrixXd>(fwd->sol_grad.data.data_handle(), static_cast<Eigen::Index>(fwd->sol_grad.data.extent(0)), static_cast<Eigen::Index>(fwd->sol_grad.data.extent(1))).col(k).norm() > 0.0, std::format("gradient column {} is empty", k));
    }

    // Threads split the work by source space and dipole component; without threads it is done in one pass
    {
        auto single = settings(false, true);
        single->use_threads = false;
        single->solname = mne::utf8_from_path(m_dir.file_path("free-single-fwd.fif"));
        auto unthreaded = std::make_shared<ForwardSolver>(single)->calculateFwd();
        MNE_VERIFY(unthreaded != nullptr);
        MNE_COMPARE(unthreaded->sol.data, fwd->sol.data);
        MNE_COMPARE(unthreaded->sol_grad.data, fwd->sol_grad.data);
    }

    // The file stores MEG and EEG as separate blocks; reading merges them again.
    const std::string path = mne::utf8_from_path(m_dir.file_path("grad-fwd.fif"));
    {
        MNE_VERIFY(fwd->write(path));
    }
    const MatrixXd G = Eigen::Map<const Eigen::MatrixXd>(fwd->sol.data.data_handle(), static_cast<Eigen::Index>(fwd->sol.data.extent(0)), static_cast<Eigen::Index>(fwd->sol.data.extent(1)));
    const MatrixXd dG = Eigen::Map<const Eigen::MatrixXd>(fwd->sol_grad.data.data_handle(), static_cast<Eigen::Index>(fwd->sol_grad.data.extent(0)), static_cast<Eigen::Index>(fwd->sol_grad.data.extent(1)));
    {
        const Forward back(path);
        MNE_COMPARE(back.sol.row_names, fwd->sol.row_names);
        MNE_COMPARE(back.sol_grad.row_names, fwd->sol_grad.row_names);
        MNE_VERIFY((Eigen::Map<const Eigen::MatrixXd>(back.sol.data.data_handle(), static_cast<Eigen::Index>(back.sol.data.extent(0)), static_cast<Eigen::Index>(back.sol.data.extent(1))) - G).norm() <= 1e-6 * G.norm());
        MNE_COMPARE(static_cast<int>(static_cast<Eigen::Index>(back.sol_grad.data.extent(0))), static_cast<int>(dG.rows()));
        MNE_VERIFY((Eigen::Map<const Eigen::MatrixXd>(back.sol_grad.data.data_handle(), static_cast<Eigen::Index>(back.sol_grad.data.extent(0)), static_cast<Eigen::Index>(back.sol_grad.data.extent(1))) - dG).norm() <= 1e-6 * dG.norm());
    }

    // Fixed orientation: G n and, per position derivative d, dG_d n (mne-python's kron(fix_rot, eye(3))).
    {
        const Forward fixed(path, {.force_fixed = true});
        MNE_COMPARE(static_cast<int>(static_cast<Eigen::Index>(fixed.sol_grad.data.extent(1))), 3 * 70);
        for (int i = 0; i < 70; ++i) {
            const Vector3d n = fixed.source_nn.row(i).cast<double>().transpose();
            MNE_VERIFY((Eigen::Map<const Eigen::MatrixXd>(fixed.sol.data.data_handle(), static_cast<Eigen::Index>(fixed.sol.data.extent(0)), static_cast<Eigen::Index>(fixed.sol.data.extent(1))).col(i) - G.middleCols(3 * i, 3) * n).norm() <= 1e-6 * G.middleCols(3 * i, 3).norm());
            for (int d = 0; d < 3; ++d) {
                const VectorXd want = dG.col(9 * i + d) * n(0) + dG.col(9 * i + 3 + d) * n(1) + dG.col(9 * i + 6 + d) * n(2);
                MNE_VERIFY((Eigen::Map<const Eigen::MatrixXd>(fixed.sol_grad.data.data_handle(), static_cast<Eigen::Index>(fixed.sol_grad.data.extent(0)), static_cast<Eigen::Index>(fixed.sol_grad.data.extent(1))).col(3 * i + d) - want).norm() <= 1e-6 * want.norm());
            }
        }
    }
}

//=============================================================================================================

void TestFwdPython::labelForward_fixed()
{
    auto fwd = std::make_shared<ForwardSolver>(settings(true, false))->calculateFwd();
    MNE_VERIFY(fwd != nullptr);
    MNE_VERIFY(fwd->isFixedOrient());
    MNE_COMPARE(fwd->nsource, 70);
    MNE_COMPARE(static_cast<int>(static_cast<Eigen::Index>(fwd->sol.data.extent(1))), 70);
    MNE_COMPARE(static_cast<int>(fwd->source_nn.rows()), 70);
    // Fixed orientation: each normal must be the source-space normal of that vertex.
    for (int i = 0; i < 70; ++i) {
        MNE_VERIFY((fwd->source_nn.row(i) - m_ref.src[0].nn.row(m_ref.src[0].vertno[static_cast<std::size_t>(m_v1Sel(i))].value())).norm() < 1e-6f);
    }

    // Reading with force_fixed must place right-hemisphere sources after the left ones:
    // mne.convert_forward_solution(ref, surf_ori=True, force_fixed=True), i.e. average patch normals
    {
        const Forward fixedRef(data("Result/ref-sample_audvis-meg-eeg-oct-6-fwd.fif"), {.force_fixed = true});
        MNE_COMPARE(static_cast<int>(fixedRef.source_rr.rows()), 7928);
        const Vector3f rr(0.009998258482913594f, -0.05067880820682111f, 0.09408170987849368f);
        const Vector3f nn(0.1567601637522126f, -0.29064558856484646f, 0.9439022157555165f);
        MNE_VERIFY((fixedRef.source_rr.row(3956).transpose() - rr).norm() < 1e-6f);
        MNE_VERIFY((fixedRef.source_nn.row(3956).transpose() - nn).norm() < 1e-6f);
        MNE_VERIFY(std::fabs(fixedRef.source_rr.cwiseAbs().cast<double>().sum() - 1069.459561085619) < 1e-4);
    }

    // mne-python's fixed conversion of the MNE-C reference: G_free * normal.
    const double absSum = Eigen::Map<const Eigen::MatrixXd>(fwd->sol.data.data_handle(), static_cast<Eigen::Index>(fwd->sol.data.extent(0)), static_cast<Eigen::Index>(fwd->sol.data.extent(1))).cwiseAbs().sum();
    MNE_VERIFY2(std::fabs(absSum - 165133.28497793473) < 1e-4 * 165133.28497793473, std::format("fixed gain abs sum {:.17g}, mne-python 165133.28497793473", absSum));

    for (int i = 0; i < 70; ++i) {
        const Vector3d nn = m_ref.src[0].nn.row(m_ref.src[0].vertno[static_cast<std::size_t>(m_v1Sel(i))].value()).cast<double>().transpose();
        const VectorXd ref = Eigen::Map<const Eigen::MatrixXd>(m_ref.sol.data.data_handle(), static_cast<Eigen::Index>(m_ref.sol.data.extent(0)), static_cast<Eigen::Index>(m_ref.sol.data.extent(1))).middleCols(3 * m_v1Sel(i), 3) * nn;
        MNE_VERIFY((Eigen::Map<const Eigen::MatrixXd>(fwd->sol.data.data_handle(), static_cast<Eigen::Index>(fwd->sol.data.extent(0)), static_cast<Eigen::Index>(fwd->sol.data.extent(1))).col(i) - ref).norm() <= 1e-4 * ref.norm());
    }
}

//=============================================================================================================

void TestFwdPython::labelForward_variants_data()
{
    mne::test::add_column<bool>("mriFrame");
    mne::test::add_column<bool>("asciiTrans");
    mne::test::add_column<bool>("meg");
    mne::test::add_column<bool>("eeg");
    mne::test::add_column<bool>("grad");
    mne::test::add_column<bool>("fixedOri");

    mne::test::new_row("MRI frame") << true << false << true << true << false << false;
    mne::test::new_row("ASCII trans, MEG only, measurement file") << false << true << true << false << true << false;
    mne::test::new_row("EEG only") << false << false << false << true << true << false;
    mne::test::new_row("fixed orientation with gradients") << false << false << true << true << true << true;
}

void TestFwdPython::labelForward_variants()
{
    MNE_FETCH(bool, mriFrame);
    MNE_FETCH(bool, asciiTrans);
    MNE_FETCH(bool, meg);
    MNE_FETCH(bool, eeg);
    MNE_FETCH(bool, grad);
    MNE_FETCH(bool, fixedOri);

    auto s = settings(fixedOri, grad);
    s->include_meg = meg;
    s->include_eeg = eeg;
    if (mriFrame) {
        s->coord_frame = FIFFV_COORD_MRI;
    }
    if (asciiTrans) {
        // FreeSurfer-style head -> MRI text transform, translation in mm.
        const mne::Transform headMri = read_trans(data("MEG/sample/all-trans.fif"), FIFFV_COORD_MRI, FIFFV_COORD_HEAD).value().inverted();
        const std::filesystem::path transFile = m_dir.file_path("head-mri.txt");
        std::ofstream out(transFile);
        MNE_VERIFY(out.is_open());
        out.precision(10);
        for (int r = 0; r < 4; ++r) {
            out << mne::matrix_view(headMri.trans)[r, 0] << ' ' << mne::matrix_view(headMri.trans)[r, 1] << ' ' << mne::matrix_view(headMri.trans)[r, 2] << ' '
                << (r < 3 ? 1000.0f * mne::matrix_view(headMri.trans)[r, 3] : 1.0f) << '\n';
        }
        out.close();
        s->mriname.clear();
        s->transname = mne::utf8_from_path(transFile);
        s->pInfo.reset();
        s->mindistoutname = mne::utf8_from_path(m_dir.file_path("omitted.txt"));
    }

    ForwardSolver computer(s);
    auto fwd = computer.calculateFwd();
    MNE_VERIFY(fwd != nullptr);
    MNE_COMPARE(fwd->nsource, 70);
    MNE_COMPARE(fwd->coord_frame, mriFrame ? FIFFV_COORD_MRI : FIFFV_COORD_HEAD);
    if (asciiTrans) {
        MNE_VERIFY(std::filesystem::exists(s->mindistoutname));
    }

    // The reference is in head coordinates: q_head = R q_mri, so G_mri = G_head R.
    const int first = meg ? 0 : 306;
    const int nChan = (meg ? 306 : 0) + (eeg ? 60 : 0);
    const Matrix3d R = mriFrame ? Matrix3d(Eigen::Map<const Eigen::Matrix4f>(m_ref.mri_head_t.trans.data()).topLeftCorner<3, 3>().cast<double>()) : Matrix3d::Identity();
    MNE_COMPARE(static_cast<int>(static_cast<Eigen::Index>(fwd->sol.data.extent(0))), nChan);
    MNE_COMPARE(fwd->sol.row_names, StringList(m_ref.sol.row_names.begin() + first, m_ref.sol.row_names.begin() + first + nChan));
    auto check = [&]() {
        for (int i = 0; i < 70; ++i) {
            MatrixXd ref = Eigen::Map<const Eigen::MatrixXd>(m_ref.sol.data.data_handle(), static_cast<Eigen::Index>(m_ref.sol.data.extent(0)), static_cast<Eigen::Index>(m_ref.sol.data.extent(1))).block(first, 3 * m_v1Sel(i), nChan, 3) * R;
            if (fixedOri) {
                ref = ref * m_ref.src[0].nn.row(m_ref.src[0].vertno[static_cast<std::size_t>(m_v1Sel(i))].value()).cast<double>().transpose();
            }
            const MatrixXd got = Eigen::Map<const Eigen::MatrixXd>(fwd->sol.data.data_handle(), static_cast<Eigen::Index>(fwd->sol.data.extent(0)), static_cast<Eigen::Index>(fwd->sol.data.extent(1))).middleCols(ref.cols() * i, ref.cols());
            MNE_VERIFY2((got - ref).norm() <= 1e-4 * ref.norm(), std::format("source {} differs by {}", i, (got - ref).norm() / ref.norm()));
        }
    };
    check();
    if (grad) {
        MNE_COMPARE(static_cast<int>(static_cast<Eigen::Index>(fwd->sol_grad.data.extent(0))), nChan);
        MNE_COMPARE(static_cast<int>(static_cast<Eigen::Index>(fwd->sol_grad.data.extent(1))), (fixedOri ? 3 : 9) * 70);
    }
    if (fixedOri) {
        // Position derivatives of the normal dipole: dG_d n from the free solution (mne-python kron(fix_rot, eye(3)))
        auto free = settings(false, true);
        free->solname = mne::utf8_from_path(m_dir.file_path("free-for-fixed-fwd.fif"));
        auto freeFwd = std::make_shared<ForwardSolver>(free)->calculateFwd();
        MNE_VERIFY(freeFwd != nullptr);
        const Eigen::Map<const Eigen::MatrixXd> dG(freeFwd->sol_grad.data.data_handle(), static_cast<Eigen::Index>(freeFwd->sol_grad.data.extent(0)), static_cast<Eigen::Index>(freeFwd->sol_grad.data.extent(1)));
        for (int i = 0; i < 70; ++i) {
            const Vector3d n = fwd->source_nn.row(i).cast<double>().transpose();
            for (int d = 0; d < 3; ++d) {
                const VectorXd want = dG.col(9 * i + d) * n(0) + dG.col(9 * i + 3 + d) * n(1) + dG.col(9 * i + 6 + d) * n(2);
                MNE_VERIFY2((Eigen::Map<const Eigen::MatrixXd>(fwd->sol_grad.data.data_handle(), static_cast<Eigen::Index>(fwd->sol_grad.data.extent(0)), static_cast<Eigen::Index>(fwd->sol_grad.data.extent(1))).col(3 * i + d) - want).norm() <= 1e-5 * want.norm(),
                            std::format("source {} derivative {}", i, d));
            }
        }
    }

    // Recomputing at the same head position must leave the MEG rows unchanged.
    if (meg) {
        MNE_VERIFY(computer.updateHeadPos(m_raw.info.dev_head_t, *fwd));
        check();
    }
}

//=============================================================================================================

void TestFwdPython::sphereForward_data()
{
    // mne-python _compute_forwards_meeg on the 78 lh.V1 sources in head coordinates with
    // make_sphere_model(r0=(0, 0, 0.04), head_radius=0.09), accurate MEG coils and EEG:
    // np.linalg.norm(G[:, 3k + c]) per channel type.
    mne::test::add_column<int>("source");
    mne::test::add_column<Vector3d>("megNorms");
    mne::test::add_column<Vector3d>("eegNorms");

    mne::test::new_row("source 0") << int{0} << Vector3d(0.0012455023232288232, 0.0008553711634315896, 0.0010237827397100762)
                                   << Vector3d(551.6501123312413, 522.8970930124603, 458.6240696616932);
    mne::test::new_row("source 40") << 40 << Vector3d(0.0007011757119319035, 0.0005468106389226044, 0.0006286912013834711)
                                    << Vector3d(502.557459453998, 461.3687151657523, 438.55365038029845);
    mne::test::new_row("source 77") << 77 << Vector3d(0.00020488718164145291, 0.00023728405477539279, 0.00020604610935806558)
                                    << Vector3d(411.14962687679156, 379.70623960737703, 405.4180262013036);
}

void TestFwdPython::sphereForward()
{
    MNE_FETCH(int, source);
    MNE_FETCH(Vector3d, megNorms);
    MNE_FETCH(Vector3d, eegNorms);

    // No BEM: MEG uses the sphere at r0, EEG the default four-layer sphere of radius 90 mm.
    auto s = settings(false, false);
    s->bemname.clear();
    s->mindist = 0.0f;
    s->filter_spaces = false;
    s->r0 = Vector3f(0.0f, 0.0f, 0.04f);
    s->eeg_sphere_rad = 0.09f;
    s->solname = mne::utf8_from_path(m_dir.file_path("sphere-fwd.fif"));
    auto fwd = std::make_shared<ForwardSolver>(s)->calculateFwd();
    MNE_VERIFY(fwd != nullptr);
    MNE_COMPARE(fwd->nsource, 78);

    Vector3d meg;
    Vector3d eeg;
    for (int c = 0; c < 3; ++c) {
        const VectorXd col = Eigen::Map<const Eigen::MatrixXd>(fwd->sol.data.data_handle(), static_cast<Eigen::Index>(fwd->sol.data.extent(0)), static_cast<Eigen::Index>(fwd->sol.data.extent(1))).col(3 * source + c);
        meg[c] = col.head(306).norm();
        eeg[c] = col.tail(60).norm();
    }
    MNE_VERIFY2((meg - megNorms).cwiseAbs().maxCoeff() < 1e-4 * megNorms.maxCoeff(),
                std::format("MEG norms {:.10g} {:.10g} {:.10g}", meg[0], meg[1], meg[2]));
    MNE_VERIFY2((eeg - eegNorms).cwiseAbs().maxCoeff() < 1e-3 * eegNorms.maxCoeff(),
                std::format("EEG norms {:.10g} {:.10g} {:.10g}", eeg[0], eeg[1], eeg[2]));
}

//=============================================================================================================

void TestFwdPython::sphereForward_modelFile()
{
    // MNE-C format: name:rad:sigma:... with unsorted layers; a model with an unparsable number is dropped whole.
    const std::string path = mne::utf8_from_path(m_dir.file_path("eeg_models.dat"));
    {
        std::ofstream file(mne::path_from_utf8(path));
        MNE_VERIFY(file.is_open());
        file << ("# name : rad : sigma ...\n"
                 "\n"
                 "Three:1.0:0.33:0.87:0.33:0.92:0.0042\n"
                 "Broken:0.9:0.33:x:1.0\n"
                 "NameOnly\n");
    }

    std::unique_ptr<EEGSphereModelSet> set(EEGSphereModelSet::fwd_load_eeg_sphere_models(path, nullptr));
    MNE_VERIFY(set != nullptr);
    MNE_COMPARE(set->nmodel(), 2);
    set->fwd_list_eeg_sphere_models();
    std::unique_ptr<EEGSphereModel> three(set->fwd_select_eeg_sphere_model("Three"));
    MNE_VERIFY(three != nullptr);
    MNE_COMPARE(three->nlayer(), 3);
    MNE_COMPARE(three->layers[0].rel_rad, 0.87f);
    MNE_COMPARE(three->layers[1].sigma, 0.0042f);
    MNE_VERIFY(set->fwd_select_eeg_sphere_model("Broken") == nullptr);
    MNE_VERIFY(set->fwd_select_eeg_sphere_model("Missing") == nullptr);
    std::unique_ptr<EEGSphereModel> fallback(set->fwd_select_eeg_sphere_model({}));
    MNE_VERIFY(fallback != nullptr);
    MNE_COMPARE(fallback->name, std::string("Default"));

    std::unique_ptr<EEGSphereModelSet> onlyDefault(EEGSphereModelSet::fwd_load_eeg_sphere_models(m_dir.file_path("none.dat"), nullptr));
    MNE_COMPARE(onlyDefault->nmodel(), 1);
    MNE_VERIFY(EEGSphereModelSet().fwd_select_eeg_sphere_model("Default") == nullptr);

    // mne-python make_sphere_model(r0=(0, 0, 0.04), head_radius=0.09, relative_radii=(0.87, 0.92, 1),
    // sigmas=(0.33, 0.0042, 0.33)) on the lh.V1 sources: np.linalg.norm(G[:, 3k + c]) over EEG.
    auto s = settings(false, false);
    s->include_meg = false;
    s->bemname.clear();
    s->mindist = 0.0f;
    s->filter_spaces = false;
    s->r0 = Vector3f(0.0f, 0.0f, 0.04f);
    s->eeg_sphere_rad = 0.09f;
    s->eeg_model_file = path;
    s->eeg_model_name = "Three";
    auto fwd = std::make_shared<ForwardSolver>(s)->calculateFwd();
    MNE_VERIFY(fwd != nullptr);
    MNE_COMPARE(static_cast<int>(static_cast<Eigen::Index>(fwd->sol.data.extent(0))), 60);

    const std::vector<std::pair<int, Vector3d>> refs{
        {28, Vector3d(370.27074684018515, 345.1938826601203, 349.37989001470487)},
        {61, Vector3d(352.97698173839217, 327.7262594697324, 338.9604653611034)},
        {77, Vector3d(325.90676712903104, 304.57117355185295, 330.43617483953057)},
    };
    for (const auto& [source, norms] : refs) {
        Vector3d got;
        for (int c = 0; c < 3; ++c)
            got[c] = Eigen::Map<const Eigen::MatrixXd>(fwd->sol.data.data_handle(), static_cast<Eigen::Index>(fwd->sol.data.extent(0)), static_cast<Eigen::Index>(fwd->sol.data.extent(1))).col(3 * source + c).norm();
        MNE_VERIFY2((got - norms).cwiseAbs().maxCoeff() < 1e-3 * norms.maxCoeff(),
                    std::format("source {}: {:.10g} {:.10g} {:.10g}", source, got[0], got[1], got[2]));
    }
}

//=============================================================================================================

void TestFwdPython::ctfCompensatedForward_data()
{
    mne::test::add_column<int>("grade");
    mne::test::new_row("third-order gradiometer") << 3;
    mne::test::new_row("uncompensated") << int{0};
}

void TestFwdPython::ctfCompensatedForward()
{
    MNE_FETCH(int, grade);

    // make_ctf_fwd_fixture.py: mne-python make_forward_solution, sphere at (0, 0, 40) mm, 7 MEG channels.
    MatrixXd ref(7, 6);
    {
        std::ifstream in(mne::path_from_utf8(std::format(MNE_FWD_DATA_DIR "/ctf_grade{}_gain.txt", grade)));
        MNE_VERIFY(in.is_open());
        for (int r = 0; r < 7; ++r)
            for (int c = 0; c < 6; ++c)
                in >> ref(r, c);
    }

    auto s = std::make_shared<ForwardSolverSettings>();
    s->include_meg = true;
    s->include_eeg = false;
    s->compute_grad = true;
    s->srcname = std::string(MNE_FWD_DATA_DIR "/two-dipole-src.fif");
    s->measname = std::format(MNE_CTF_COMP_DATA_DIR "/ctf_grade{}_raw.fif", grade);
    s->mriname.clear();
    s->transname.clear();
    s->mri_head_ident = true;
    s->bemname.clear();
    s->r0 = Vector3f(0.0f, 0.0f, 0.04f);
    s->mindist = 0.0f;
    s->filter_spaces = false;
    s->do_all = true;
    s->solname = mne::utf8_from_path(m_dir.file_path("ctf-fwd.fif"));
    s->checkIntegrity();
    auto fwd = std::make_shared<ForwardSolver>(s)->calculateFwd();
    MNE_VERIFY(fwd != nullptr);
    MNE_COMPARE(static_cast<int>(static_cast<Eigen::Index>(fwd->sol.data.extent(0))), 7);
    MNE_COMPARE(static_cast<int>(static_cast<Eigen::Index>(fwd->sol.data.extent(1))), 6);
    const double err = (Eigen::Map<const Eigen::MatrixXd>(fwd->sol.data.data_handle(), static_cast<Eigen::Index>(fwd->sol.data.extent(0)), static_cast<Eigen::Index>(fwd->sol.data.extent(1))) - ref).norm() / ref.norm();
    MNE_VERIFY2(err < 1e-4, std::format("gain differs from mne-python by {}", err));

    // Compensated position derivatives (fwd_comp_field_grad): column 9 s + 3 c + d is dG_c / dr_d of
    // source s, against mne-python's central differences with h = 0.1 mm in the fixture.
    MatrixXd refGrad(7, 18);
    {
        std::ifstream in(mne::path_from_utf8(std::format(MNE_FWD_DATA_DIR "/ctf_grade{}_grad.txt", grade)));
        MNE_VERIFY(in.is_open());
        for (int r = 0; r < 7; ++r)
            for (int c = 0; c < 18; ++c)
                in >> refGrad(r, c);
    }
    const Eigen::Map<const Eigen::MatrixXd> dG(fwd->sol_grad.data.data_handle(), static_cast<Eigen::Index>(fwd->sol_grad.data.extent(0)), static_cast<Eigen::Index>(fwd->sol_grad.data.extent(1)));
    MNE_COMPARE(static_cast<int>(dG.cols()), 18);
    const double gradErr = (dG - refGrad).norm() / refGrad.norm();
    MNE_VERIFY2(gradErr < 1e-3, std::format("gradient differs by {}", gradErr));

    // Without gradients the sphere model takes the vector-field path (fwd_comp_field_vec).
    s->compute_grad = false;
    auto vecFwd = std::make_shared<ForwardSolver>(s)->calculateFwd();
    MNE_VERIFY(vecFwd != nullptr);
    const double vecErr = (Eigen::Map<const Eigen::MatrixXd>(vecFwd->sol.data.data_handle(), static_cast<Eigen::Index>(vecFwd->sol.data.extent(0)), static_cast<Eigen::Index>(vecFwd->sol.data.extent(1))) - ref).norm() / ref.norm();
    MNE_VERIFY2(vecErr < 1e-4, std::format("vector-field gain differs by {}", vecErr));

    // The BEM takes the single-orientation path (fwd_comp_field); mne-python on the one-layer BEM of the fixture.
    MatrixXd bemRef(7, 6);
    {
        std::ifstream in(mne::path_from_utf8(std::format(MNE_FWD_DATA_DIR "/ctf_grade{}_bem_gain.txt", grade)));
        MNE_VERIFY(in.is_open());
        for (int r = 0; r < 7; ++r)
            for (int c = 0; c < 6; ++c)
                in >> bemRef(r, c);
    }
    // Like MNE-C, the surfaces are read from the -sol name; a file without a solution has it recomputed.
    mne::TemporaryDirectory bemDir;
    s->bemname = mne::utf8_from_path(bemDir.file_path("one-layer-bem.fif"));
    ScopedLogCapture capture;
    MNE_VERIFY(std::make_shared<ForwardSolver>(s)->calculateFwd() == nullptr);
    MNE_VERIFY2(capture.count(mne::Log::Level::Critical, std::regex("Cannot open .*one-layer-bem-sol.fif")) == 2, capture.dump().c_str());
    MNE_VERIFY2(capture.contains(mne::Log::Level::Critical, "ForwardSolver::calculateFwd - the forward computation could not be set up."), capture.dump().c_str());
    std::error_code copyError;
    MNE_VERIFY(std::filesystem::copy_file(MNE_FWD_DATA_DIR "/one-layer-bem.fif", bemDir.file_path("one-layer-bem-sol.fif"), copyError));
    auto bemFwd = std::make_shared<ForwardSolver>(s)->calculateFwd();
    MNE_VERIFY(bemFwd != nullptr);
    const double bemErr = (Eigen::Map<const Eigen::MatrixXd>(bemFwd->sol.data.data_handle(), static_cast<Eigen::Index>(bemFwd->sol.data.extent(0)), static_cast<Eigen::Index>(bemFwd->sol.data.extent(1))) - bemRef).norm() / bemRef.norm();
    MNE_VERIFY2(bemErr < 1e-3, std::format("BEM gain differs from mne-python by {}", bemErr));
}

//=============================================================================================================
// MAIN
//=============================================================================================================

MNE_TEST_MAIN(TestFwdPython, MNE_TEST(gradient_sphereMeg), MNE_TEST_DATA(gradient_bemMeg), MNE_TEST_DATA(gradient_bemEeg), MNE_TEST(gradient_sphereEeg), MNE_TEST(labelForward_free), MNE_TEST(labelForward_fixed), MNE_TEST_DATA(labelForward_variants), MNE_TEST_DATA(sphereForward), MNE_TEST(sphereForward_modelFile), MNE_TEST_DATA(ctfCompensatedForward))

#include <vector>
